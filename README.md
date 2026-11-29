# OrthoBridge

Code and benchmark suite for **OrthoBridge: Drift-Free Orthogonal Gauss-Markov Bridging with Exact Branch-and-Bound Indexing for Time Series Imputation**.

If you have a univariate time series with missing stretches—isolated sensor glitches, long interior blackouts, or missing values right at the tail—`OrthoBridge` fills them in using complete historical windows from the same series. There is no neural training loop or GPU required, and every originally observed value is kept bit-for-bit intact in `float64`.

---

## How It Works (The Short Version)

Most imputation methods struggle on at least one of three fronts: simple interpolators lose periodic structure over long gaps, standard kNN retrieval drifts when the series level shifts over time, and deep models need per-series training and still stumble on trailing dropouts.

`OrthoBridge` tackles this in four straightforward steps:

1. **Drift-free periodic decomposition (`ANOVA-EB`)**: Locally detrends each historical window before estimating its phase template, shrinks weak seasonality automatically via an ANOVA variance ratio, and maps everything into a shared zero-mean anomaly space with lag-1 persistence $\phi$.
2. **Soft-anchored Ornstein-Uhlenbeck (`OU`) bridging**: Instead of pinning a gap rigidly to a single noisy boundary point, it builds exponentially weighted soft anchors on one side (leading/tail gaps) or both sides (interior gaps) and computes the closed-form discrete OU conditional bridge.
3. **Calibrated multi-donor fusion**: For interior gaps, it picks top-ranked donor pairs that agree both with the observed contexts and with each other across the gap, then blends them with diversity-discounted Gibbs weights. For boundary gaps, it scores donors by replaying them causally on recent observed prefixes and damps the ensemble back toward the OU prior whenever donors disagree.
4. **Exact branch-and-bound indexing**: Checking all $N \times N$ donor pairs exhaustively gets slow as the bank grows. `OrthoBridgeIndex` lazily builds a PAA-guided partition tree with same-row lag and step-difference envelopes, pruning non-competitive donor pairs while returning the exact same lexicographic top-$K$ ranking as a full scan (evaluated with conservative `float64` slack).

---

## Installation

Python 3.10+ is required. Run the commands below from the repository root.

Core `OrthoBridge`, `JointBridge`, the quickstart demo, and pure-NumPy baselines (`Linear`, `Seasonal`, `Hankel-SoftImpute`, `Observed-kNN`, `Seasonal-kNN`) only need NumPy:

```bash
python -m pip install -e .
```

Optional extras depending on what you want to run:

```bash
# SciPy-backed classical baselines (Graph-Laplacian, KDTree-kNN)
python -m pip install -e ".[baselines]"

# Deep neural baselines (BRITS, CSDI, SAITS, ImputeFormer, TimeMixer, HELIX)
python -m pip install -e ".[neural]"

# Downstream 96-step foundation forecasters (Chronos-2, TimesFM3, Moirai-2-Small)
python -m pip install -e ".[forecast]"
```

---

## Quickstart

The fastest way to see everything in action is to run the bundled demo script. It verifies exact `scan` vs. `tree` parity across `block`, `tail`, `leading`, and `point` missingness on synthetic data, and then repairs a real 512-step window from the `ERCOT` power-grid dataset:

```bash
python examples/quickstart_demo.py
```

Using `OrthoBridgeIndex` directly in Python takes just a few lines:

```python
import numpy as np
from orthobridge import OrthoBridgeIndex

rng = np.random.default_rng(42)
t = np.arange(512)

# 128 complete historical windows of length 512
bank = np.sin(2 * np.pi * (t + np.arange(128)[:, None]) / 24) + 0.1 * rng.normal(size=(128, 512))

# A query window with both an interior blackout and a trailing dropout
query = np.sin(2 * np.pi * (t + 7) / 24) + 0.05 * rng.normal(size=512)
query[180:240] = np.nan
query[460:] = np.nan

index = OrthoBridgeIndex(bank, period=24)
result = index.repair(query, shrinkage=0.75, backend="auto")

assert np.isfinite(result.values).all()
obs = np.isfinite(query)
assert np.array_equal(result.values[obs].view("u8"), query[obs].view("u8"))
```

A quick tip: if you are repairing many queries against the same historical bank, reuse one `OrthoBridgeIndex` instance rather than calling `ortho_bridge_repair(...)` in a loop—that way the bank decomposition and search tree are only computed once.

---

## Where Everything Lives

```text
src/orthobridge/
    ortho_bridge.py                 Core OrthoBridgeIndex, branch-and-bound tree, and OU bridge
    joint_bridge.py                 Hard-anchored two-donor JointBridge control (internal gaps only)
    protocol.py                     70/10/20 loader, deterministic masking, calibration, and metrics
    forecasters.py                  Wrappers for Chronos-2, TimesFM3, and Moirai-2-Small
    _validation.py                  Shared array and scalar validation helpers
    baselines/
        __init__.py                 Unified method registry used by all benchmark scripts
        classical.py                Linear, Seasonal, Hankel-SoftImpute, Graph-Laplacian
        retrieval.py                Observed-kNN, KDTree-kNN, Seasonal-kNN
        neural.py                   BRITS, CSDI, SAITS, ImputeFormer, TimeMixer, HELIX
        timemixer/                  Vendored upstream TimeMixer model and layers
configs/
    benchmark_20datasets.json       Main 20-dataset protocol and OrthoBridge hyperparameters
    ablation_efficiency.json        Diagnostic panel for component ablation and scan-vs-tree timing
    downstream_forecast.json        Settings for downstream and natural-missingness forecasting
data/
    orthobridge_datasets_uv512.npz  Compressed float64 archive of all 21 benchmark series (~10 MB)
    datasets_metadata.json          Split boundaries, periods, frozen origins, scales, and citations
examples/
    quickstart_demo.py              Minimal end-to-end verification and ERCOT walkthrough
scripts/
    run_imputation_benchmark.py     Main 20-dataset imputation benchmark (Sections 6.2 & 6.3)
    run_ablation_and_efficiency.py  Ablation ladder and scan-vs-tree pruning benchmark (Section 6.4)
    run_downstream_forecast.py      Downstream 96-step forecasting experiments (Sections 6.5 & 6.6)
```

---

## Bundled Benchmark Datasets

All 21 univariate series used in the paper are shipped directly in `data/orthobridge_datasets_uv512.npz` alongside `data/datasets_metadata.json`, so you do not need to download external archives to run the imputation benchmarks.

Every series follows a strict chronological `70% / 10% / 20%` train/validation/test split. Up to $N \le 512$ complete length-512 donor windows are drawn strictly inside the training prefix $t_{\mathrm{fit}} = \lfloor 0.7T \rfloor - 512$, ensuring no future values leak into normalization, donor banks, or model training.

| Paper Name | Dataset ID | Domain | Length $T$ | Freq. / $P_{\mathrm{meta}}$ | Donors $N$ | Source Reference |
|---|---|---|---:|---|---:|---|
| `ETT-h1` | `ett_hourly_ot` | Power Grid | 17,420 | 1h / 24 | 512 | Zhou et al., AAAI 2021 (Informer) |
| `GEFCom17` | `fev_proenfo_gfc17` | Power Grid | 17,544 | 1h / 24 | 512 | Hong et al., IJF 2019 (GEFCom2017) |
| `ERCOT` | `fev_ercot_1h` | Power Grid | 154,872 | 1h / 24 | 480 | Shchur et al., arXiv:2509.26468 (fev-bench) |
| `Aus-Demand` | `monash_australian_electricity_demand` | Power Grid | 230,784 | 30min / 48 | 512 | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `SDWPF` | `fev_kdd_cup_2022_30t` | Wind Energy | 11,758 | 30min / 48 | 434 | Zhou et al., Sci. Data 2024 (SDWPF) |
| `Solar-1h` | `fev_solar_with_weather_1h` | Solar Energy | 49,648 | 1h / 24 | 512 | Shchur et al., arXiv:2509.26468 (fev-bench) |
| `Wind-1m` | `australian_wind_farms_minutely` | Wind Energy | 527,040 | 1min / 1440 | 504 | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `Solar-4s` | `monash_solar_4_seconds` | Solar Energy | 7,397,222 | 4s / 21600 | 512 | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `Jena-Weather` | `jena_weather_hourly` | Meteorology | 8,784 | 1h / 24 | 461 | Aksu et al., arXiv:2410.10393 (GIFT-Eval) |
| `KDD-Air` | `monash_kdd_cup_2018` | Air Quality | 10,898 | 1h / 24 | 2 | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `Oikolab` | `monash_oikolab_weather` | Meteorology | 100,057 | 1h / 24 | 512 | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `Seattle-Loop` | `seattle_loop_hourly` | Traffic | 8,760 | 1h / 24 | 512 | Cui et al., IEEE TITS 2020 |
| `Pedestrian` | `monash_pedestrian_counts` | Mobility | 26,443 | 1h / 24 | 512 | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `Cockatoo` | `fev_proenfo_cockatoo` | Smart Building | 17,544 | 1h / 24 | 512 | Miller et al., Sci. Data 2020 (BDG2) |
| `Ocean-Vel` | `time_current_velocity_h` | Oceanography | 5,327 | 1h / 24 | 512 | Qiao et al., arXiv:2602.12147 (TIME) |
| `Coastal-TS` | `time_coastal_t_s_h` | Oceanography | 6,673 | 1h / 24 | 512 | Qiao et al., arXiv:2602.12147 (TIME) |
| `Exchange` | `exchange_rate` | Finance | 7,588 | 1d / 5 | 512 | Lai et al., SIGIR 2018 |
| `M4-Daily` | `m4_daily` | Macroeconomics | 8,533 | 1d / 7 | 512 | Makridakis et al., IJF 2020 (M4) |
| `BizIT-App` | `gift_bizitobs_application` | Cloud IT | 8,834 | 10s / 8640 | 512 | Aksu et al., arXiv:2410.10393 (GIFT-Eval) |
| `THU-Motor` | `mcc5_thu_motor` | Industrial | 1,152,000 | step / 1 | 512 | Chen et al., arXiv:2601.02278 (MCC5-THU) |
| `Beijing-Air`* | `lotsa_beijing_air_quality` | Air Quality | 35,064 | 1h / 24 | 61 | Woo et al., ICML 2024 (LOTSA) |

*\*Evaluated in Section 6.6 on pre-existing natural sensor dropouts with zero artificial masking.*

---

## Reproducing the Paper Experiments

### 1. Main 20-Dataset Imputation Benchmark (Sections 6.2 & 6.3)

Evaluate `OrthoBridge` and all non-neural baselines across the 20 principal datasets, 5 test seeds (`42..46`), and missing rates `10%..50%` under `block` and `tail` masking:

```bash
python scripts/run_imputation_benchmark.py \
    --datasets principal20 \
    --methods non_neural \
    --modes block,tail \
    --rates 0.1,0.2,0.3,0.4,0.5 \
    --seeds 42,43,44,45,46 \
    --output-dir outputs/imputation_benchmark
```

To include the 6 deep neural baselines (`brits`, `csdi`, `saits`, `imputeformer`, `timemixer`, `helix`), install `.[neural]` and switch to `--methods all14 --device cuda:0`.

To include the hard-anchored two-donor control (`joint_bridge`, interior gaps only), pass an explicit comma-separated method list—`non_neural` and `all14` are standalone presets and cannot be combined with extra method names in `--methods`:

```bash
python scripts/run_imputation_benchmark.py \
    --datasets principal20 \
    --methods ortho_calibrated,joint_bridge \
    --modes block \
    --rates 0.1,0.2,0.3,0.4,0.5 \
    --seeds 42,43,44,45,46 \
    --output-dir outputs/imputation_joint_bridge
```

### 2. Component Ablation & Index Pruning Benchmark (Section 6.4)

Run the ablation ladder (`ortho_base` -> `ortho_top1_hard` -> `ortho_fixed` -> `ortho_calibrated`) together with the paired 5-repeat `scan` vs. `tree` timing and pruning check:

```bash
python scripts/run_ablation_and_efficiency.py \
    --output-dir outputs/ablation_efficiency
```

### 3. Downstream & Natural-Missingness 96-Step Forecasting (Sections 6.5 & 6.6)

Install `.[forecast]` to evaluate downstream forecasting with `Chronos-2`, `TimesFM3`, and `Moirai-2-Small`. By default, checkpoints are pulled from Hugging Face (`amazon/chronos-2`, `google/timesfm-3.0-pytorch` pinned at revision `43046b85ec22d584a13f8098c2ed39c889e129c2` with `timesfm==3.0.2`, and `Salesforce/moirai-2.0-R-small`), or you can point to local weights in `configs/downstream_forecast.json`.

Use distinct `--output-dir` paths when running Sections 6.6 and 6.5 separately (both write `downstream_forecast_summary.json`), or pass `--section both` to combine them into a single file:

```bash
# Section 6.6: Real sensor dropouts (no artificial masking)
python scripts/run_downstream_forecast.py \
    --section 6.6 \
    --forecasters chronos2,timesfm3,moirai2_small \
    --device cuda:0 \
    --output-dir outputs/downstream_forecast_sec66

# Section 6.5: Controlled block & tail missingness across the 20 datasets
python scripts/run_downstream_forecast.py \
    --section 6.5 \
    --forecasters chronos2,timesfm3,moirai2_small \
    --device cuda:0 \
    --output-dir outputs/downstream_forecast_sec65
```
