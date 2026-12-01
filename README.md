# OrthoBridge

Code and benchmark suite for **OrthoBridge: Drift-Free Orthogonal Gauss-Markov Bridging with Exact Branch-and-Bound Indexing for Time Series Imputation**.

`OrthoBridge` repairs missing stretches in univariate time series—isolated sensor glitches, multi-period interior blackouts, or trailing boundary dropouts—using complete historical windows from the same series. No neural training loop or GPU is required, and every originally observed value is preserved bit-for-bit in IEEE 754 `float64`.

---

## Method Overview

1. **Drift-free periodic decomposition (`ANOVA-EB`)**: Locally detrends each historical window over a half-period neighborhood before estimating its phase template modulo $P$, shrinks weak seasonality via a pooled one-way ANOVA F-ratio, and maps all windows into a zero-mean anomaly space $Z$ with closed-form lag-1 persistence $\phi$.
2. **Soft-anchored Ornstein-Uhlenbeck (`OU`) bridging**: Builds exponentially weighted soft anchors over nearby observed timestamps on one side ($|\partial G|=1$, leading/tail gaps) or both sides ($|\partial G|=2$, interior gaps) and evaluates the closed-form discrete OU conditional expectation and step variances.
3. **Calibrated multi-donor trajectory fusion**: Scores ordered donor pairs on interior gaps using variance-normalized compatibility and blends the top-$K_2$ pairs with row-appearance-discounted Gibbs weights; on single-anchor boundary gaps, combines context MSE with causal prefix replay and consensus disagreement damping.
4. **Exact multi-tier branch-and-bound indexing**: `OrthoBridgeIndex` lazily constructs a PAA-guided range tree with same-row lag-16 and cumulative step-difference envelopes, pruning non-competitive donor pairs while returning the exact same lexicographic top-$K$ ranking as an exhaustive scan (evaluated with conservative `float64` safeguards).

---

## Minimal Environment & Installation

- **Python**: `>= 3.10` (`3.10`–`3.12` recommended for PyTorch and foundation-forecaster wheels).
- **Hardware**: Any x86-64 or ARM64 CPU suffices for `OrthoBridge`, `JointBridge`, and all classical/retrieval baselines (`>= 8 GB` RAM). A CUDA-capable GPU (`>= 8 GB` VRAM) is recommended only when training the 6 deep neural baselines or running the 3 pretrained foundation forecasters.

Run the commands below from the repository root (`OrthoBridge/`):

### 1. Core `OrthoBridge` (NumPy only)

Installs `OrthoBridge`, `JointBridge`, the quickstart demo, and pure-NumPy baselines (`Linear`, `Seasonal`, `Hankel-SoftImpute`, `Observed-kNN`, `Seasonal-kNN`):

```bash
python -m pip install -e .
```

### 2. Classical & Spatial-Tree Baselines (`SciPy`)

Adds `scipy>=1.10` and `threadpoolctl>=3.1` for `Graph-Laplacian` (both univariate and multichannel) and `KDTree-kNN`:

```bash
python -m pip install -e ".[baselines]"
```

### 3. Deep Neural Imputation Baselines (`PyTorch` + `PyPOTS`)

Adds `torch>=2.1` and `pypots>=1.5` for `BRITS`, `CSDI`, `SAITS`, `ImputeFormer`, `TimeMixer` (vendored at commit `e2461058` with its Apache-2.0 license), and `HELIX`:

```bash
python -m pip install -e ".[neural]"
```

### 4. Downstream 96-Step Foundation Forecasters (`Chronos-2`, `TimesFM 3.0`, `Moirai-2-Small`)

Install the forecasting dependencies first, then install `uni2ts` (`Moirai-2`) from its pinned upstream commit with `--no-deps` so its legacy upper bounds (`torch<2.5`, `numpy~=1.26`) do not conflict with `Chronos-2` and `TimesFM 3.0`:

```bash
python -m pip install -e ".[forecast]"
python -m pip install --no-deps "git+https://github.com/SalesforceAIResearch/uni2ts.git@cfd46d4510ed8896f263116f32928eede05b0a75"
```

*(If you prefer isolated virtual environments per forecaster, `scripts/run_downstream_forecast.py` also accepts `--forecasters chronos2`, `--forecasters timesfm3`, or `--forecasters moirai2_small` individually and merges results into the same summary file.)*

---

## Quickstart

Verify `scan` vs. `tree` exactness across `block`, `tail`, `leading`, and `point` masks on synthetic data and repair a real 512-step `ERCOT` power-grid window:

```bash
python examples/quickstart_demo.py
```

Direct Python API usage:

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

When repairing multiple queries against the same historical bank, reuse a single `OrthoBridgeIndex` instance so bank decomposition and range-tree construction run only once.

---

## Repository Structure

```text
src/orthobridge/
    ortho_bridge.py                 Core OrthoBridgeIndex, multi-tier range tree, and OU bridge
    joint_bridge.py                 Hard-anchored two-donor JointBridge control (interior gaps)
    protocol.py                     70/10/20 loader (UV & MV), masking, calibration, and metrics
    forecasters.py                  Pretrained Chronos-2, TimesFM3, and Moirai-2-Small wrappers
    _validation.py                  Array and scalar validation helpers
    baselines/
        __init__.py                 Unified UV & MV method registries
        classical.py                Linear, Seasonal, Hankel-SoftImpute, Graph-Laplacian (UV/MV)
        retrieval.py                Observed-kNN, KDTree-kNN, Seasonal-kNN
        neural.py                   BRITS, CSDI, SAITS, ImputeFormer, TimeMixer, HELIX (UV/MV)
        timemixer/                  Vendored upstream TimeMixer model, layers, and LICENSE
configs/
    benchmark_20datasets.json       Main 20-dataset UV protocol and OrthoBridge hyperparameters
    multivariate_10datasets.json    10-dataset multichannel MV-sync / MV-target settings
    ablation_efficiency.json        6-dataset diagnostic ablation and scan-vs-tree timing settings
    downstream_forecast.json        96-step downstream forecasting settings and pinned HF revisions
data/
    orthobridge_datasets_uv512.npz  Compressed float64 archive of all 21 univariate series (~10 MB)
    orthobridge_datasets_mv512.npz  Compressed float64 archive of the 10 multichannel series (~58 MB)
    datasets_metadata.json          Splits, periods, frozen origins, channel names, and SHA-256s
examples/
    quickstart_demo.py              Minimal end-to-end verification and ERCOT walkthrough
scripts/
    run_imputation_benchmark.py     20-dataset UV benchmark & paired JointBridge study (Secs. 6.2 & 6.3)
    run_multivariate_benchmark.py   10-dataset MV-sync / MV-target comparison (Sec. 6.2, Table 3)
    run_ablation_and_efficiency.py  Ablation ladder & scan-vs-tree pruning benchmark (Sec. 6.3)
    download_forecasters.py         Helper to pre-download pinned Hugging Face forecaster weights
    run_downstream_forecast.py      Controlled & natural-missing 96-step forecasting (Sec. 6.4)
```

---

## Bundled Benchmark Datasets

All benchmark time series are bundled directly under `data/`—no external dataset downloads are needed:
- `data/orthobridge_datasets_uv512.npz`: all 21 univariate series (20 principal datasets + `Beijing-Air` for natural-missingness forecasting).
- `data/orthobridge_datasets_mv512.npz`: full multichannel arrays `[T, C]` (target at column `0`) for the 10 multichannel datasets evaluated in Section 6.2 (Table 3).

Every series follows a strict chronological `70% / 10% / 20%` train/validation/test split. Up to $N \le 512$ complete length-512 donor windows are extracted strictly within $t_{\mathrm{fit}} = \lfloor 0.7T \rfloor - 512$.

| Paper Name | Dataset ID | Domain | Length $T$ | Freq. / $P_{\mathrm{meta}}$ | Donors $N$ | MV Channels $C$ | Source Reference |
|---|---|---|---:|---|---:|---:|---|
| `ETT-h1` | `ett_hourly_ot` | Power Grid | 17,420 | 1h / 24 | 512 | 7 | Zhou et al., AAAI 2021 (Informer) |
| `GEFCom17` | `fev_proenfo_gfc17` | Power Grid | 17,544 | 1h / 24 | 512 | 2 | Hong et al., IJF 2019 (GEFCom2017) |
| `ERCOT` | `fev_ercot_1h` | Power Grid | 154,872 | 1h / 24 | 480 | — | Shchur et al., NeurIPS D&B 2026 (fev-bench) |
| `Aus-Demand` | `monash_australian_electricity_demand` | Power Grid | 230,784 | 30min / 48 | 512 | — | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `SDWPF` | `fev_kdd_cup_2022_30t` | Wind Energy | 11,758 | 30min / 48 | 434 | 10 | Zhou et al., Sci. Data 2024 (SDWPF) |
| `Solar-1h` | `fev_solar_with_weather_1h` | Solar Energy | 49,648 | 1h / 24 | 512 | 10 | Shchur et al., NeurIPS D&B 2026 (fev-bench) |
| `Wind-1m` | `australian_wind_farms_minutely` | Wind Energy | 527,040 | 1min / 1440 | 504 | — | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `Solar-4s` | `monash_solar_4_seconds` | Solar Energy | 7,397,222 | 4s / 21600 | 512 | — | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `Jena-Weather` | `jena_weather_hourly` | Meteorology | 8,784 | 1h / 24 | 461 | 21 | Aksu et al., arXiv:2410.10393 (GIFT-Eval) |
| `KDD-Air` | `monash_kdd_cup_2018` | Air Quality | 10,898 | 1h / 24 | 2 | — | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `Oikolab` | `monash_oikolab_weather` | Meteorology | 100,057 | 1h / 24 | 512 | — | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `Seattle-Loop` | `seattle_loop_hourly` | Traffic | 8,760 | 1h / 24 | 512 | — | Cui et al., IEEE TITS 2020 |
| `Pedestrian` | `monash_pedestrian_counts` | Mobility | 26,443 | 1h / 24 | 512 | — | Godahewa et al., NeurIPS D&B 2021 (Monash) |
| `Cockatoo` | `fev_proenfo_cockatoo` | Smart Building | 17,544 | 1h / 24 | 512 | 6 | Miller et al., Sci. Data 2020 (BDG2) |
| `Ocean-Vel` | `time_current_velocity_h` | Oceanography | 5,327 | 1h / 24 | 512 | 6 | Qiao et al., ICML 2026 (TIME) |
| `Coastal-TS` | `time_coastal_t_s_h` | Oceanography | 6,673 | 1h / 24 | 512 | 3 | Qiao et al., ICML 2026 (TIME) |
| `Exchange` | `exchange_rate` | Finance | 7,588 | 1d / 5 | 512 | — | Lai et al., SIGIR 2018 |
| `M4-Daily` | `m4_daily` | Macroeconomics | 8,533 | 1d / 7 | 512 | — | Makridakis et al., IJF 2020 (M4) |
| `BizIT-App` | `gift_bizitobs_application` | Cloud IT | 8,834 | 10s / 8640 | 512 | 34 | Aksu et al., arXiv:2410.10393 (GIFT-Eval) |
| `THU-Motor` | `mcc5_thu_motor` | Industrial | 1,152,000 | step / 1 | 512 | 7 | Chen et al., arXiv:2601.02278 (MCC5-THU) |
| `Beijing-Air`* | `lotsa_beijing_air_quality` | Air Quality | 35,064 | 1h / 24 | 61 | — | Woo et al., ICML 2024 (LOTSA) |

*\*Evaluated in Section 6.4 (Table 7) on pre-existing natural sensor dropouts with zero artificial masking.*

---

## Downloading & Connecting Pretrained Foundation Forecasters

Section 6.4 evaluates 96-step downstream forecasting with three public Hugging Face checkpoints. Model weights are **not** stored inside Git; `FoundationForecaster` pins the exact commit hashes used in the paper:

| Forecaster Key | Paper Name | Hugging Face Repository | Pinned Commit (`revision`) |
|---|---|---|---|
| `chronos2` | `Chronos-2` | [https://huggingface.co/amazon/chronos-2](https://huggingface.co/amazon/chronos-2) | `29ec3766d36d6f73f0696f85560a422f50e8498c` |
| `timesfm3` | `TimesFM3` | [https://huggingface.co/google/timesfm-3.0-pytorch](https://huggingface.co/google/timesfm-3.0-pytorch) | `43046b85ec22d584a13f8098c2ed39c889e129c2` |
| `moirai2_small` | `Moirai-2` | [https://huggingface.co/Salesforce/moirai-2.0-R-small](https://huggingface.co/Salesforce/moirai-2.0-R-small) | `30f43ff08c8494f4943ae1521e9d4e94a0fbb389` |

You can connect these checkpoints in any of three ways:

1. **Automatic download on first run (online)**: Run `scripts/run_downstream_forecast.py` directly; `FoundationForecaster` downloads and caches the pinned revision from Hugging Face automatically.
2. **Pre-download to a local folder (recommended for offline GPU nodes)**:
   ```bash
   python scripts/download_forecasters.py --output-dir checkpoints
   ```
   This saves `checkpoints/chronos2/`, `checkpoints/timesfm3/`, and `checkpoints/moirai2_small/` (ignored by Git) and loads them offline via `--checkpoints-dir checkpoints`.
3. **Custom local paths or Python API**: Pass `--chronos2-path /path/to/chronos2`, `--timesfm3-path /path/to/timesfm3`, `--moirai2-path /path/to/moirai2` on the CLI, edit `"forecasters"` in `configs/downstream_forecast.json`, or instantiate directly in Python:
   ```python
   from orthobridge.forecasters import FoundationForecaster

   fc = FoundationForecaster("chronos2", model_id_or_path="checkpoints/chronos2", device="cuda:0")
   preds_96 = fc.predict(repaired_histories_512)  # shape: [batch, 96]
   ```

---

## Reproducing the Paper Experiments

To match single-core CPU timing measurements, set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` before running timing benchmarks.

### 1. Main 20-Dataset Imputation Benchmark (Section 6.2, Table 2, Fig. 4, Fig. 5a)

Run `OrthoBridge` and all non-neural baselines across the 20 principal datasets, 5 test seeds (`42..46`), and missing rates `10%..50%` under `block` and `tail` masking:

```bash
python scripts/run_imputation_benchmark.py \
    --datasets principal20 \
    --methods non_neural \
    --modes block,tail \
    --rates 0.1,0.2,0.3,0.4,0.5 \
    --seeds 42,43,44,45,46 \
    --output-dir outputs/imputation_benchmark
```

To reproduce the full 14-method table including the 6 deep neural baselines (`brits`, `csdi`, `saits`, `imputeformer`, `timemixer`, `helix`), install `.[neural]` and pass `--methods all14 --device cuda:0`. Outputs (`summary_metrics.csv`, `per_dataset_metrics.csv`, `rate_curves.csv`, and `summary_metrics.json` with domain breakdowns and 20-dataset `auto` pair-pruning statistics) are saved under `--output-dir`.

### 2. Multivariate Outage Comparison on 10 Multichannel Datasets (Section 6.2, Table 3)

Compare univariate `OrthoBridge` (`UV`) against multichannel baselines under synchronized station-wide outages (`MV-sync`) and target-only masking (`MV-target`):

```bash
# Fast CPU run with multichannel Graph-Laplacian + univariate OrthoBridge
python scripts/run_multivariate_benchmark.py \
    --datasets mv10 \
    --methods graph_laplacian \
    --views UV,MV-sync,MV-target \
    --output-dir outputs/multivariate_benchmark

# Full Table 3 including all 6 multichannel baselines (Graph-Laplacian + 5 neural models)
python scripts/run_multivariate_benchmark.py \
    --datasets mv10 \
    --methods all6 \
    --views UV,MV-sync,MV-target \
    --device cuda:0 \
    --output-dir outputs/multivariate_benchmark
```

### 3. Paired `JointBridge` Control, Ablation & Index Pruning (Section 6.3, Tables 4–5, Figs. 5b–d & 6a–b)

Run the paired comparison between `OrthoBridge` and hard-anchored `JointBridge` on identical two-anchor `block` intervals across both Test and Validation splits (Table 4 & Figure 5b):

```bash
python scripts/run_imputation_benchmark.py \
    --datasets principal20 \
    --methods ortho_calibrated,joint_bridge \
    --modes block \
    --paired-joint-bridge \
    --output-dir outputs/imputation_joint_bridge
```

Run the 6-dataset component ablation ladder (`ortho_base` -> `ortho_top1_hard` -> `ortho_fixed` -> `ortho_calibrated`) and the paired `scan` vs. `tree` runtime and candidate-pruning benchmark (Figure 5c–d, Table 5, and Figure 6a–b):

```bash
python scripts/run_ablation_and_efficiency.py \
    --output-dir outputs/ablation_efficiency
```

### 4. Downstream & Natural-Missingness 96-Step Forecasting (Section 6.4, Tables 6–7, Fig. 6c–d)

After installing `.[forecast]` + `uni2ts` (and optionally pre-downloading weights into `checkpoints/`), run natural sensor dropouts (Table 7), controlled `block`/`tail` missingness across the 20 datasets (Table 6), or `--task both`:

```bash
# Table 7 & Fig. 6d: Natural sensor dropouts across 5 streams (no artificial masking)
python scripts/run_downstream_forecast.py \
    --task natural \
    --methods all14 \
    --forecasters chronos2,timesfm3,moirai2_small \
    --checkpoints-dir checkpoints \
    --device cuda:0 \
    --output-dir outputs/downstream_forecast

# Table 6 & Fig. 6c: Controlled block & tail missingness across the 20 principal datasets
python scripts/run_downstream_forecast.py \
    --task controlled \
    --methods all14 \
    --forecasters chronos2,timesfm3,moirai2_small \
    --checkpoints-dir checkpoints \
    --device cuda:0 \
    --output-dir outputs/downstream_forecast
```

*(Omit `--checkpoints-dir checkpoints` to stream pinned weights directly from Hugging Face, or use `--methods non_neural` for a fast training-free run without neural imputers.)*
