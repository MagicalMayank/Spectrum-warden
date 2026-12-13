import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import resource_scheduler as rs
import scheduler_api as api


def test_held_out_split_lengths_and_metrics():
    res = rs.run_simulation(n_users=6, n_ttis=200, total_prbs=100, seed=42)
    assert res["train_ttis"] == 120
    assert res["eval_ttis"] == 80
    assert res["eval_start_tti"] == 120

    for name, m in res["schedulers"].items():
        assert len(m["tp_over_time"]) == 80, f"{name} should only report held-out 40% TTIs"
        assert len(m["avg_user_tp"]) == 6
        assert sum(m["prb_allocation"]) == 100
        assert pytest.approx(sum(m["avg_user_tp"]), rel=1e-9) == m["total_tp"]
        assert pytest.approx(m["total_tp"] / 100.0, rel=1e-9) == m["spectral_eff"]
        # Mean per-user throughput across held-out TTIs equals mean of tp_over_time
        assert pytest.approx(np.mean(m["avg_user_tp"]), rel=1e-9) == np.mean(m["tp_over_time"])


def test_held_out_eval_excludes_training_ttis():
    """Round Robin throughput is deterministic given CQI; verify metrics use only the last 40%."""
    n_users, n_ttis, total_prbs, seed = 4, 100, 40, 17
    cqi_trace = rs.generate_cqi_trace(n_users, n_ttis, seed)
    split = int(0.6 * n_ttis)

    # Equal 10 PRBs/user every TTI for Round Robin (40 PRBs / 4 users)
    held_out_bps = rs.cqi_to_bps(cqi_trace[split:]) * 10.0
    expected_avg_user = held_out_bps.mean(axis=0)

    res = rs.run_simulation(n_users=n_users, n_ttis=n_ttis, total_prbs=total_prbs, seed=seed)
    rr = res["schedulers"]["Round Robin"]
    np.testing.assert_allclose(rr["avg_user_tp"], expected_avg_user, rtol=1e-9)
    assert pytest.approx(expected_avg_user.sum(), rel=1e-9) == rr["total_tp"]


def test_fast_predict_matches_sklearn_pipeline():
    cqi = rs.generate_cqi_trace(6, 150, seed=5)
    queue = rs.generate_queue_lengths(6, 150, seed=6)
    model = rs.build_ml_scheduler(cqi, queue, total_prbs=100)

    bps = rs.cqi_to_bps(cqi[-1]).astype(float)
    feats = rs._extract_features(cqi[-1], queue[-1], bps)
    np.testing.assert_allclose(rs._predict_weights(model, feats), model.predict(feats), atol=1e-10)


def test_jain_fairness_bounds():
    assert rs.jain_fairness(np.array([100.0, 100.0, 100.0, 100.0])) == pytest.approx(1.0)
    assert rs.jain_fairness(np.array([100.0, 0.0, 0.0, 0.0])) == pytest.approx(0.25)
    assert rs.jain_fairness(np.zeros(4)) == pytest.approx(1.0)


def test_summarize_metric_student_t_ci():
    vals = [10.0, 12.0, 14.0, 16.0, 18.0]
    s = rs.summarize_metric(vals)
    assert s["mean"] == pytest.approx(14.0)
    expected_std = np.std(vals, ddof=1)
    expected_ci95 = rs._T_CRIT_95[4] * expected_std / np.sqrt(5)
    assert s["std"] == pytest.approx(expected_std)
    assert s["ci95"] == pytest.approx(expected_ci95)
    assert s["ci95_low"] == pytest.approx(14.0 - expected_ci95)
    assert s["ci95_high"] == pytest.approx(14.0 + expected_ci95)

    single = rs.summarize_metric([42.0])
    assert single["mean"] == 42.0
    assert single["ci95"] == 0.0


def test_run_experiment_10_seeds():
    exp = rs.run_experiment(n_users=6, n_ttis=200, total_prbs=100, n_seeds=10, base_seed=42)
    assert exp["n_seeds"] == 10
    assert exp["train_ttis"] == 120
    assert exp["eval_ttis"] == 80
    assert len(exp["seeds"]) == 10
    # Ensure CQI seed and Queue seed (seed + 1) do not collide across runs
    used_rng_seeds = {s for s in exp["seeds"]} | {s + 1 for s in exp["seeds"]}
    assert len(used_rng_seeds) == 20

    for name in ["Round Robin", "Max-CQI", "Proportional Fair", "ML Regression"]:
        m = exp["schedulers"][name]
        for metric in ["total_tp", "fairness", "spectral_eff"]:
            assert m[metric]["n"] == 10
            assert m[metric]["ci95"] > 0.0
            assert m[metric]["ci95_low"] < m[metric]["mean"] < m[metric]["ci95_high"]

    assert "tp_gap_pct" in exp["ml_vs_pf"]
    assert "fairness_gap" in exp["ml_vs_pf"]


def test_api_handlers():
    assert api.health() == {"status": "ok"}
    sim = api.simulate(api.SimRequest(n_users=4, n_ttis=200, total_prbs=50, seed=7))
    assert sim["eval_ttis"] == 80
    assert "latency_ms" in sim

    exp = api.experiment(api.ExperimentRequest(n_users=4, n_ttis=200, total_prbs=50, n_seeds=10, include_sample=True))
    assert exp["n_seeds"] == 10
    assert exp["eval_ttis"] == 80
    assert "sample_run" in exp
    assert "latency_ms" in exp
