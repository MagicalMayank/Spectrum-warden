"""
Predictive Resource Allocation in 5G
=====================================
Simulates a 5G gNB (base station) downlink scheduler with:

  Schedulers  : Round Robin | Proportional Fair | Max-CQI | ML-Regression
  ML model    : Ridge Regression — predicts per-user PRB weights from
                channel/queue features (trained on first 60%, evaluated on held-out 40%)
  Metrics     : total throughput, Jain fairness index, spectral efficiency
                reported as mean ± 95% confidence interval across 10+ random seeds

Channel model:
  - N users, each with a Markov-correlated CQI (1–15) per TTI
  - CQI → modulation order → bits-per-PRB (3GPP TS 38.214 Table 5.2.2.1-2)
  - Total PRBs per TTI: configurable (default 100, matching 20 MHz NR band)

Run:
  python resource_scheduler.py                          # 10-seed experiment (held-out 40%)
  python resource_scheduler.py --users 8 --ttis 2000 --seeds 20
"""

import argparse
import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# 95% two-tailed Student's t critical values for df = 1..30
_T_CRIT_95 = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595,
    26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
}

# ── CQI → bits-per-PRB table ─────────────────────────────────────────────────
# Spectral efficiencies (bits/symbol) follow the 64-QAM CQI table in
# 3GPP TS 38.214 (Table 5.2.2.1-2). Bits per PRB per slot is approximated as
# efficiency x 144 resource elements (12 subcarriers x 12 data symbols).
# This is a simplified model (no overhead/MIMO), strictly increasing with CQI.
CQI_EFFICIENCY = np.array([0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758,
                           1.4766, 1.9141, 2.4063, 2.7305, 3.3223, 3.9023,
                           4.5234, 5.1152, 5.5547])
CQI_BPS = np.round(CQI_EFFICIENCY * 144).astype(int)
CQI_TO_BPS = {i + 1: int(v) for i, v in enumerate(CQI_BPS)}


def cqi_to_bps(cqi_arr: np.ndarray) -> np.ndarray:
    """Vectorised CQI → bits-per-PRB lookup."""
    return CQI_BPS[np.clip(cqi_arr.astype(int) - 1, 0, 14)]


# ── channel simulation ───────────────────────────────────────────────────────

def generate_cqi_trace(n_users: int, n_ttis: int, seed: int = 42) -> np.ndarray:
    """
    Simulate per-user CQI over time using a first-order Markov model.
    Each user's CQI drifts slowly (correlated in time, realistic for slow fading).
    Returns array shape (n_ttis, n_users), values in [1, 15].
    """
    rng = np.random.default_rng(seed)
    cqi = np.zeros((n_ttis, n_users), dtype=float)
    cqi[0] = rng.integers(3, 13, size=n_users)  # start mid-range
    for t in range(1, n_ttis):
        delta = rng.integers(-1, 2, size=n_users)   # -1, 0, or +1
        cqi[t] = np.clip(cqi[t-1] + delta, 1, 15)
    return cqi.astype(int)


def generate_queue_lengths(n_users: int, n_ttis: int, seed: int = 7) -> np.ndarray:
    """
    Simulate per-user buffer queue lengths (bytes).
    Higher queue → user has more data waiting → should be prioritised.
    """
    rng = np.random.default_rng(seed)
    q = np.zeros((n_ttis, n_users), dtype=float)
    q[0] = rng.uniform(1000, 8000, size=n_users)
    for t in range(1, n_ttis):
        arrivals = rng.exponential(scale=2000, size=n_users)
        q[t] = np.clip(q[t-1] + arrivals - 1500, 500, 20000)
    return q


# ── schedulers ───────────────────────────────────────────────────────────────

def allocate_prbs(weights: np.ndarray, total_prbs: int) -> np.ndarray:
    """
    Distribute PRBs proportionally to weights.
    Each user gets at least 1 PRB (if total_prbs >= n_users).
    """
    w = np.maximum(weights, 0)
    if w.sum() == 0:
        w = np.ones_like(w)
    prbs = (w / w.sum() * total_prbs).astype(int)
    # distribute remainder
    remainder = total_prbs - prbs.sum()
    idx = np.argsort(-(w / w.sum() * total_prbs - prbs))
    for i in range(int(remainder)):
        prbs[idx[i % len(idx)]] += 1
    return prbs


def scheduler_round_robin(cqi: np.ndarray, queue: np.ndarray,
                           history: np.ndarray, total_prbs: int) -> np.ndarray:
    """Equal PRB split — ignores channel quality entirely."""
    n = len(cqi)
    return allocate_prbs(np.ones(n), total_prbs)


def scheduler_max_cqi(cqi: np.ndarray, queue: np.ndarray,
                       history: np.ndarray, total_prbs: int) -> np.ndarray:
    """
    Greedy: maximise cell throughput by giving all PRBs to the best-channel user.
    Highly unfair but maximum spectral efficiency.
    """
    weights = cqi_to_bps(cqi).astype(float)
    weights = weights ** 3          # sharpen the winner-takes-all effect
    return allocate_prbs(weights, total_prbs)


def scheduler_proportional_fair(cqi: np.ndarray, queue: np.ndarray,
                                  history: np.ndarray, total_prbs: int) -> np.ndarray:
    """
    PF: allocate proportional to current_rate / average_past_rate.
    Standard in LTE/5G — balances fairness and efficiency.
    history: running average throughput per user.
    """
    current_rate = cqi_to_bps(cqi).astype(float)
    avg_rate     = np.maximum(history, 1.0)
    weights      = current_rate / avg_rate
    return allocate_prbs(weights, total_prbs)


def _extract_features(cqi: np.ndarray, queue: np.ndarray, bps: np.ndarray) -> np.ndarray:
    """Build per-user feature matrix [CQI, bits/PRB, queue, norm_cqi, queue_rank]."""
    n_users = len(cqi)
    mean_cqi = float(cqi.mean()) if cqi.mean() > 0 else 1.0
    q_ranks = n_users - np.argsort(np.argsort(queue))  # 1 = highest queue
    return np.column_stack([cqi, bps, queue, cqi / mean_cqi, q_ranks]).astype(float)


def build_ml_scheduler(cqi_trace: np.ndarray, queue_trace: np.ndarray,
                       total_prbs: int, history_window: int = 20):
    """
    Train a Ridge Regression model on (features → optimal PRB allocation).
    Labels are generated by running Proportional Fair on the training data
    (PF is the industry baseline; regression learns to approximate it
    from raw features without needing past history at inference time).

    Features per user:
      - CQI
      - bits_per_prb (from CQI)
      - queue_length
      - normalised_cqi  (cqi / mean_cqi)
      - queue_rank      (rank of queue among users)

    Returns fitted Pipeline (StandardScaler + Ridge).
    """
    n_ttis, n_users = cqi_trace.shape
    eff_window = min(history_window, max(1, n_ttis // 4))
    X_chunks, y_chunks = [], []

    # simulate PF history for label generation
    hist = np.ones(n_users) * 500.0
    alpha = 0.01

    for t in range(eff_window, n_ttis):
        cqi   = cqi_trace[t]
        queue = queue_trace[t]
        bps   = cqi_to_bps(cqi).astype(float)

        # PF labels
        prbs_pf = scheduler_proportional_fair(cqi, queue, hist, total_prbs)
        throughput = prbs_pf * bps

        X_chunks.append(_extract_features(cqi, queue, bps))
        y_chunks.append(prbs_pf)

        hist = (1 - alpha) * hist + alpha * throughput

    X = np.vstack(X_chunks)
    y = np.concatenate(y_chunks)
    model = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=1.0))])
    model.fit(X, y)
    return model


def _predict_weights(model, feats: np.ndarray) -> np.ndarray:
    """Fast linear prediction for StandardScaler+Ridge Pipeline; fallback to model.predict."""
    if isinstance(model, Pipeline) and 'scaler' in model.named_steps and 'ridge' in model.named_steps:
        scaler = model.named_steps['scaler']
        ridge = model.named_steps['ridge']
        scaled = (feats - scaler.mean_) / scaler.scale_
        return scaled @ ridge.coef_ + ridge.intercept_
    return model.predict(feats)


def scheduler_ml(cqi: np.ndarray, queue: np.ndarray,
                 history: np.ndarray, total_prbs: int,
                 model) -> np.ndarray:
    """
    Use the trained regression model to predict per-user PRB allocation.
    """
    bps = cqi_to_bps(cqi).astype(float)
    feats = _extract_features(cqi, queue, bps)
    raw_weights = _predict_weights(model, feats)
    return allocate_prbs(raw_weights, total_prbs)


# ── statistics & fairness ────────────────────────────────────────────────────

def jain_fairness(throughputs: np.ndarray) -> float:
    """
    Jain's Fairness Index ∈ (0, 1]. 1.0 = perfectly fair.
    J = (Σxᵢ)² / (n · Σxᵢ²)
    """
    s  = throughputs.sum()
    s2 = (throughputs ** 2).sum()
    if s2 == 0:
        return 1.0
    return float(s ** 2 / (len(throughputs) * s2))


def _t_crit_95(df: int) -> float:
    """Two-tailed 95% Student's t critical value for degrees of freedom df."""
    if df <= 0:
        return 0.0
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    return 1.95996 + 2.37227 / df + 2.8225 / (df ** 2)


def summarize_metric(values) -> dict:
    """Compute mean, sample std, min/max, and 95% Student-t CI half-width."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    if n <= 1:
        return {
            'mean': mean,
            'std': 0.0,
            'ci95': 0.0,
            'ci95_low': mean,
            'ci95_high': mean,
            'min': mean,
            'max': mean,
            'n': n,
        }
    std = float(arr.std(ddof=1))
    ci95 = float(_t_crit_95(n - 1) * std / np.sqrt(n))
    return {
        'mean': mean,
        'std': std,
        'ci95': ci95,
        'ci95_low': mean - ci95,
        'ci95_high': mean + ci95,
        'min': float(arr.min()),
        'max': float(arr.max()),
        'n': n,
    }


# ── main simulation loop ─────────────────────────────────────────────────────

def run_simulation(n_users: int = 6, n_ttis: int = 1000,
                   total_prbs: int = 100, seed: int = 42,
                   train_ratio: float = 0.6) -> dict:
    """
    Run all four schedulers on the same channel/queue trace.
    The ML model is trained on the first 60% of the trace; all schedulers warm up
    on the first 60% (so stateful baselines like PF build rate history naturally)
    and metrics are reported strictly on the held-out 40% of the trace.
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    if n_ttis < 10:
        raise ValueError(f"n_ttis must be >= 10, got {n_ttis}")

    cqi_trace   = generate_cqi_trace(n_users, n_ttis, seed)
    queue_trace = generate_queue_lengths(n_users, n_ttis, seed + 1)

    # Train ML model strictly on the first 60% of the trace
    split     = int(train_ratio * n_ttis)
    eval_ttis = n_ttis - split
    ml_model  = build_ml_scheduler(cqi_trace[:split], queue_trace[:split], total_prbs)

    schedulers = {
        'Round Robin':        scheduler_round_robin,
        'Max-CQI':            scheduler_max_cqi,
        'Proportional Fair':  scheduler_proportional_fair,
        'ML Regression':      lambda cqi, q, h, p: scheduler_ml(cqi, q, h, p, ml_model),
    }

    results = {}
    alpha   = 0.01   # EMA smoothing for PF history

    for name, sched_fn in schedulers.items():
        user_tp    = np.zeros(n_users)     # cumulative throughput over held-out 40%
        history    = np.ones(n_users) * 500.0
        tp_per_tti = []
        last_prbs  = np.zeros(n_users, dtype=int)

        for t in range(n_ttis):
            cqi   = cqi_trace[t]
            queue = queue_trace[t]
            bps   = cqi_to_bps(cqi).astype(float)

            prbs       = sched_fn(cqi, queue, history, total_prbs)
            throughput = prbs * bps
            history    = (1 - alpha) * history + alpha * throughput

            # Accumulate evaluation metrics strictly on held-out 40% (t >= split)
            if t >= split:
                user_tp += throughput
                tp_per_tti.append(throughput.copy())
            if t == n_ttis - 1:
                last_prbs = prbs.copy()

        tp_per_tti = np.array(tp_per_tti)   # (eval_ttis, n_users)
        avg_tp     = user_tp / eval_ttis

        results[name] = {
            'avg_user_tp':    avg_tp.tolist(),                  # bits/TTI per user (held-out)
            'total_tp':       float(avg_tp.sum()),              # total cell bits/TTI (held-out)
            'fairness':       jain_fairness(avg_tp),
            'tp_over_time':   tp_per_tti.mean(axis=1).tolist(), # mean UE throughput per held-out TTI
            'spectral_eff':   float(avg_tp.sum() / total_prbs), # bits/PRB/TTI (held-out)
            'prb_allocation': last_prbs.tolist(),
        }

    return {
        'schedulers':     results,
        'n_users':        n_users,
        'n_ttis':         n_ttis,
        'train_ttis':     split,
        'eval_ttis':      eval_ttis,
        'eval_start_tti': split,
        'train_ratio':    train_ratio,
        'total_prbs':     total_prbs,
        'seed':           seed,
        'cqi_sample':     cqi_trace[-1].tolist(),
        'queue_sample':   queue_trace[-1].tolist(),
        'ml_features':    ['CQI', 'bits/PRB', 'queue length', 'norm CQI', 'queue rank'],
    }


def run_experiment(n_users: int = 6, n_ttis: int = 1000,
                   total_prbs: int = 100, n_seeds: int = 10,
                   base_seed: int = 42, seeds: list | None = None,
                   train_ratio: float = 0.6) -> dict:
    """
    Run the held-out 40% evaluation across multiple independent random seeds
    and aggregate mean ± 95% confidence interval for every scheduler.
    """
    if seeds is not None:
        seed_list = [int(s) for s in seeds]
    else:
        if n_seeds < 1:
            raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")
        # Step by 10 so seed and (seed + 1) queue RNG never overlap across runs
        seed_list = [base_seed + i * 10 for i in range(n_seeds)]

    runs = [
        run_simulation(n_users, n_ttis, total_prbs, seed=s, train_ratio=train_ratio)
        for s in seed_list
    ]

    sched_names = list(runs[0]['schedulers'].keys())
    summary = {}
    for name in sched_names:
        tps   = [r['schedulers'][name]['total_tp'] for r in runs]
        fairs = [r['schedulers'][name]['fairness'] for r in runs]
        effs  = [r['schedulers'][name]['spectral_eff'] for r in runs]
        summary[name] = {
            'total_tp':     summarize_metric(tps),
            'fairness':     summarize_metric(fairs),
            'spectral_eff': summarize_metric(effs),
        }

    tp_gaps = [
        (r['schedulers']['ML Regression']['total_tp'] - r['schedulers']['Proportional Fair']['total_tp'])
        / r['schedulers']['Proportional Fair']['total_tp'] * 100.0
        for r in runs
    ]
    fair_gaps = [
        r['schedulers']['ML Regression']['fairness'] - r['schedulers']['Proportional Fair']['fairness']
        for r in runs
    ]

    return {
        'n_users':     n_users,
        'n_ttis':      n_ttis,
        'train_ttis':  runs[0]['train_ttis'],
        'eval_ttis':   runs[0]['eval_ttis'],
        'train_ratio': train_ratio,
        'total_prbs':  total_prbs,
        'n_seeds':     len(seed_list),
        'seeds':       seed_list,
        'ci_level':    0.95,
        'schedulers':  summary,
        'ml_vs_pf': {
            'tp_gap_pct':   summarize_metric(tp_gaps),
            'fairness_gap': summarize_metric(fair_gaps),
        },
    }


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description='5G Resource Scheduler Experiment (held-out 40% eval)')
    p.add_argument('--users',  type=int, default=6,    help='Number of UEs')
    p.add_argument('--ttis',   type=int, default=1000, help='Total simulation TTIs (60% train / 40% held-out eval)')
    p.add_argument('--prbs',   type=int, default=100,  help='PRBs per TTI')
    p.add_argument('--seeds',  type=int, default=10,   help='Number of independent random seeds (>=10 recommended)')
    p.add_argument('--seed',   type=int, default=42,   help='Base random seed')
    p.add_argument('--json',   action='store_true',    help='Print full JSON output')
    args = p.parse_args()

    if args.seeds == 1:
        res = run_simulation(args.users, args.ttis, args.prbs, args.seed)
        if args.json:
            print(json.dumps(res, indent=2))
            return
        print(f"\n  5G Scheduler Eval (held-out 40%: last {res['eval_ttis']}/{res['n_ttis']} TTIs) "
              f"— {args.users} UEs, {args.prbs} PRBs, seed={args.seed}\n")
        print(f"  {'Scheduler':<20} {'Total TP':>12} {'Fairness':>10} {'Spec Eff':>12}")
        print("  " + "─" * 58)
        for name, r in res['schedulers'].items():
            print(f"  {name:<20} {r['total_tp']:>10.0f}   {r['fairness']:>8.4f}   {r['spectral_eff']:>10.2f}")
        print()
        return

    exp = run_experiment(args.users, args.ttis, args.prbs,
                         n_seeds=args.seeds, base_seed=args.seed)
    if args.json:
        print(json.dumps(exp, indent=2))
        return

    print(f"\n  5G Scheduler Experiment — {args.users} UEs, {args.prbs} PRBs/TTI, "
          f"{exp['n_ttis']} TTIs (train: first {exp['train_ttis']}, held-out eval: last {exp['eval_ttis']})")
    print(f"  Aggregated across {exp['n_seeds']} random seeds (mean ± 95% Student-t CI)\n")
    print(f"  {'Scheduler':<20} {'Total TP (bits/TTI)':>24} {'Jain Fairness':>20} {'Spec Eff (bits/PRB)':>22}")
    print("  " + "─" * 90)
    for name, m in exp['schedulers'].items():
        tp_str   = f"{m['total_tp']['mean']:7.0f} ± {m['total_tp']['ci95']:<5.0f}"
        fair_str = f"{m['fairness']['mean']:.4f} ± {m['fairness']['ci95']:.4f}"
        eff_str  = f"{m['spectral_eff']['mean']:6.2f} ± {m['spectral_eff']['ci95']:<5.2f}"
        print(f"  {name:<20} {tp_str:>24} {fair_str:>20} {eff_str:>22}")

    gap_tp = exp['ml_vs_pf']['tp_gap_pct']
    gap_f  = exp['ml_vs_pf']['fairness_gap']
    print("\n  Paired ML Regression vs Proportional Fair (held-out 40%):")
    print(f"    Throughput Δ : {gap_tp['mean']:+.2f}% ± {gap_tp['ci95']:.2f}%  (95% CI)")
    print(f"    Fairness Δ   : {gap_f['mean']:+.4f} ± {gap_f['ci95']:.4f}  (95% CI)\n")


if __name__ == '__main__':
    main()
