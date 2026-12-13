# Spectrum Warden — 5G NR MAC-Layer Resource Scheduler Benchmark

A reproducible 5G gNB (base station) downlink Physical Resource Block (PRB) scheduler benchmark comparing classic MAC-layer baselines (**Round Robin**, **Max-CQI**, **Proportional Fair**) against a stateless **Ridge Regression** allocator trained via imitation learning — complete with a FastAPI service and interactive Vue + Chart.js dashboard.

---

## Experimental Methodology

Most toy scheduler scripts train on a trace and report metrics over the same trace on a single random seed. **Spectrum Warden** treats scheduler evaluation as a controlled experiment:

1. **Strict 60% / 40% Temporal Split (Zero Evaluation Leakage)**
   - **First 60% of TTIs (`train_ttis`)**: Used to train the Ridge Regression model on Proportional Fair (PF) labels, and to warm up stateful baselines (PF's exponential moving average rate history) naturally.
   - **Held-out 40% of TTIs (`eval_ttis`)**: All reported metrics — total cell throughput, Jain's fairness index, spectral efficiency, per-UE throughput, and time-series plots — are measured **strictly on the unseen last 40% of each trace**.
2. **Multi-Seed Evaluation with 95% Confidence Intervals**
   - Evaluates across **10+ independent random seeds** (stepped by 10 so CQI and queue RNG seeds `seed` and `seed + 1` never collide across runs).
   - Aggregates **Mean ± 95% Student's *t* Confidence Interval** (`df = n_seeds - 1`) for every scheduler, plus paired `ML Regression vs. Proportional Fair` throughput and fairness deltas.

---

## Schedulers & Channel Model

### Channel & Traffic Model
- **Time-Varying CQI**: Per-UE Markov-correlated Channel Quality Indicator (`1–15`) across `1 ms` Transmission Time Intervals (TTIs), modeling slow fading.
- **3GPP Spectral Efficiency Mapping**: Maps CQI `1–15` to bits per PRB using the 64-QAM CQI efficiency table in **3GPP TS 38.214 (Table 5.2.2.1-2)** multiplied by `144` resource elements per PRB (`12 subcarriers × 12 data symbols`).
- **Per-UE Buffer Queues**: Exponential packet arrivals with drain modeling per-UE backlog (`500–20,000` bytes).
- **Configurable Bandwidth**: Default `100` PRBs/TTI (matching a 20 MHz 5G NR carrier at 15 kHz SCS).

### Compared Schedulers

| Scheduler | Policy | State Required | Trade-off |
|---|---|---|---|
| **Round Robin** | Equal PRB split across all UEs | Stateless | High fairness, lowest throughput |
| **Max-CQI** | Greedy allocation weighted by `(bits/PRB)^3` | Stateless | Highest cell throughput, lowest fairness |
| **Proportional Fair** | Weighted by `current_rate / avg_past_rate` (EMA `α = 0.01`) | Stateful (`history`) | Industry baseline balancing throughput & fairness |
| **ML Regression** | `StandardScaler + Ridge(α=1.0)` trained on PF PRB targets | Stateless at inference | Matches PF throughput without tracking per-UE rate history |

### ML Features (5 features per UE per TTI)
1. `cqi` — Raw Channel Quality Indicator (`1–15`)
2. `bits_prb` — 3GPP TS 38.214 bits per PRB
3. `queue_len` — Current UE buffer length (bytes)
4. `norm_cqi` — Relative channel quality (`cqi / mean(cqi)`)
5. `queue_rank` — Queue urgency rank among active UEs (`1` = largest queue)

---

## Benchmark Results (Held-Out 40% Evaluation)

### Default Configuration: 6 UEs, 100 PRBs/TTI, 1,000 TTIs (600 train / 400 held-out eval), 10 seeds

| Scheduler | Total TP (bits/TTI) | Jain Fairness | Spec Eff (bits/PRB) |
|---|---|---|---|
| **Round Robin** | `31,916 ± 3,715` | `0.8773 ± 0.0256` | `319.16 ± 37.15` |
| **Max-CQI** | `60,461 ± 3,963` | `0.7012 ± 0.0628` | `604.61 ± 39.63` |
| **Proportional Fair** | `40,831 ± 3,728` | `0.8778 ± 0.0319` | `408.31 ± 37.28` |
| **ML Regression** | `41,100 ± 3,634` | `0.8273 ± 0.0343` | `411.00 ± 36.34` |

- **Paired ML Regression vs. PF (95% CI)**: Throughput Δ = `+0.80% ± 3.37%`, Fairness Δ = `-0.0504 ± 0.0162`

### Extended Configuration: 8 UEs, 100 PRBs/TTI, 2,000 TTIs (1,200 train / 800 held-out eval), 20 seeds

| Scheduler | Total TP (bits/TTI) | Jain Fairness | Spec Eff (bits/PRB) |
|---|---|---|---|
| **Round Robin** | `32,117 ± 1,657` | `0.9269 ± 0.0139` | `321.17 ± 16.57` |
| **Max-CQI** | `62,666 ± 1,168` | `0.7697 ± 0.0303` | `626.66 ± 11.68` |
| **Proportional Fair** | `41,713 ± 1,653` | `0.9333 ± 0.0126` | `417.13 ± 16.53` |
| **ML Regression** | `41,643 ± 1,484` | `0.8872 ± 0.0207` | `416.43 ± 14.84` |

- **Paired ML Regression vs. PF (95% CI)**: Throughput Δ = `-0.08% ± 0.90%`, Fairness Δ = `-0.0460 ± 0.0103`

**Key Takeaway**: Across 10 and 20 independent seeds on unseen TTIs, the stateless Ridge Regression model matches Proportional Fair's cell throughput within ~1%, while incurring a consistent, statistically significant `~0.046–0.050` drop in Jain's fairness index because it does not maintain per-UE historical throughput state at inference time.

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements_scheduler.txt
```

### 2. Run CLI Experiments
```bash
# Default: 10-seed experiment (6 UEs, 1000 TTIs, 100 PRBs, held-out 40% eval)
python resource_scheduler.py

# Custom 20-seed experiment
python resource_scheduler.py --users 8 --ttis 2000 --prbs 100 --seeds 20

# Machine-readable JSON output
python resource_scheduler.py --seeds 10 --json

# Single-seed run (still evaluated strictly on held-out 40%)
python resource_scheduler.py --seeds 1 --seed 42
```

### 3. Run the FastAPI Backend & Web Dashboard
```bash
uvicorn scheduler_api:app --reload --port 8001
```
Endpoints:
- `GET /health` — Health check
- `POST /simulate` — Single-seed held-out 40% evaluation
- `POST /experiment` — Multi-seed experiment (`n_seeds >= 1`) returning `mean`, `std`, `ci95`, `ci95_low`, `ci95_high`, and paired `ml_vs_pf` statistics

Open `scheduler_ui.html` in any browser (set `API` in its script to `http://localhost:8001` for live backend execution, or use the built-in offline browser fallback).

### 4. Run Tests
```bash
pytest -v
```
*(If your environment has an incompatible global `pytest-flask` plugin installed, run `pytest -p no:flask -v`.)*

---

## Honest Design Notes & Limitations
- **Imitation Ceiling**: The Ridge Regression model is trained on Proportional Fair PRB allocations, so its goal is to approximate PF from instantaneous channel/queue features rather than outperform it.
- **Channel Abstraction**: The link model uses Markov-correlated CQI with 3GPP spectral efficiencies without MIMO layers, HARQ retransmissions, PDCCH control overhead, or path-loss/interference geometry.
- **Stateless Inference Trade-off**: Because `ML Regression` omits per-UE historical average throughput, users experiencing persistently poor channels receive fewer PRBs than under stateful PF, explaining the ~0.05 Jain fairness gap observed across multi-seed experiments.

---

## Repository Structure

```text
.
├── resource_scheduler.py       # Core simulator, schedulers, held-out 40% eval & multi-seed CI engine
├── scheduler_api.py            # FastAPI backend (/simulate, /experiment, /health)
├── scheduler_ui.html           # Interactive Vue 3 + Chart.js benchmark dashboard
├── requirements_scheduler.txt  # Python dependencies
├── tests/
│   └── test_scheduler.py       # Unit & API tests (split integrity, Student-t CI, multi-seed)
└── README.md
```
