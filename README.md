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

## Installation and quickstart

Run the commands from the checkout root. The NumPy core supports Python 3.10+. Use Python 3.11 or 3.12 for the neural and forecasting environments. Install the dependency group for the experiment.

```bash
python -m pip install .                  # core
python -m pip install ".[baselines]"      # SciPy
python -m pip install ".[neural]"         # PyTorch + PyPOTS
```

The quickstart checks exact scan/tree agreement and observed-value preservation, then repairs a real ERCOT window. The registry check resolves the paper method IDs and the installed TimeMixer sources.

```bash
python examples/quickstart.py
python scripts/check_paper_install.py
```

With `.[neural]` installed, exercise all six neural baselines on two real training windows and one test window. This single-epoch check verifies training, imputation and preservation of observed values.

```bash
python scripts/check_paper_install.py --exercise-neural
```

### Python API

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

## Methods and controls

The main comparison fits `ortho_calibrated` and 13 baselines using the training prefix: `linear`, `seasonal`, `hankel_softimpute`, `graph_laplacian`, `observed_knn`, `kdtree_knn`, `seasonal_knn`, `brits`, `csdi`, `saits`, `imputeformer`, `timemixer`, `helix`. The multichannel comparison uses Graph-Laplacian, BRITS, CSDI, SAITS, ImputeFormer and HELIX. Neural baselines train for 50 epochs in the paper setting. PyPOTS is pinned to 1.5. The TimeMixer sources and their original license are bundled at revision `e24610583b36fdd8c76cc17a8df4e65759a5f460`.

`joint_bridge` is the two-anchor control. The ablation ladder is `ortho_base`, `ortho_top1_hard`, `ortho_fixed`, `ortho_calibrated`. Two-sided `edtwbi` is evaluated on the interior ERCOT gap in Figure 1 and requires two observed flanks. See `configs/release_inventory.json` for import targets.

## Benchmark data · Table 2

`data/orthobridge_datasets_uv512.npz` contains 21 real target series. The 20 principal datasets enter the main benchmark. Beijing-Air is used in the natural-dropout experiment. `data/orthobridge_datasets_mv512.npz` contains ten multichannel matrices, with the target in column zero. `data/datasets_metadata.json` records provenance, license scope, channel order, frequency, split indices, masking and seeds, and archive and member checksums. The scripts read NPZ files directly.

```bash
python scripts/prepare_data.py --verify --summary-csv outputs/datasets.csv
```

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
| `Beijing-Air` | `lotsa_beijing_air_quality` | Air Quality | 35,064 | 1h / 24 | 61 | — | Woo et al., ICML 2024 (LOTSA) |

The chronological split is 70/10/20. The fit prefix ends 512 steps before the training boundary. The metadata distinguishes collection terms from the original series’ terms. Rows marked “Unspecified for original data” need a separate rights check before redistribution. To rebuild from pinned public inputs, allow space for the 6.51 GB motor-data ZIP, downloaded inputs and generated archives. Use a new destination directory.

```bash
python -m pip install pyarrow==24.0.0 pandas==2.2.3
python scripts/prepare_data.py --rebuild outputs/rebuilt-data --source-cache outputs/download-cache
```

The bundled TimeMixer source retains its upstream license. This checkout does not specify a separate license for the original OrthoBridge code.

## Forecast weights, source revisions and offline use

Each model takes 512 repaired observations and produces 96 point forecasts. Its adapter loads the pinned weights and performs inference. Budget 8 GiB RAM or VRAM per loaded model as a starting point. Reduce `--batch-size` for smaller devices. Download sizes cover the two inference files.

| CLI key | Hugging Face weights and revision | Source and commit | Weights / source license | Download | Offline override |
|---|---|---|---|---:|---|
| `chronos2` | [amazon/chronos-2 @ `29ec3766d36d6f73f0696f85560a422f50e8498c`](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c) | [chronos-forecasting==2.2.2 @ `fd533389c300660f9d8e3a00fcb29e4ca1174745`](https://github.com/amazon-science/chronos-forecasting/tree/fd533389c300660f9d8e3a00fcb29e4ca1174745) | Apache-2.0 / Apache-2.0 | 478 MB | `--chronos2-path` |
| `timesfm3` | [google/timesfm-3.0-pytorch @ `43046b85ec22d584a13f8098c2ed39c889e129c2`](https://huggingface.co/google/timesfm-3.0-pytorch/tree/43046b85ec22d584a13f8098c2ed39c889e129c2) | [timesfm==3.0.2 @ `8cb0628371af142e16b8c232cc9fbf667ffb12f9`](https://github.com/google-research/timesfm/tree/8cb0628371af142e16b8c232cc9fbf667ffb12f9) | TimesFM Non-Commercial License v1.0 / Apache-2.0 | 1323 MB | `--timesfm3-path` |
| `moirai2_small` | [Salesforce/moirai-2.0-R-small @ `30f43ff08c8494f4943ae1521e9d4e94a0fbb389`](https://huggingface.co/Salesforce/moirai-2.0-R-small/tree/30f43ff08c8494f4943ae1521e9d4e94a0fbb389) | [uni2ts==2.0.0 @ `cfd46d4510ed8896f263116f32928eede05b0a75`](https://github.com/SalesforceAIResearch/uni2ts/tree/cfd46d4510ed8896f263116f32928eede05b0a75) | CC-BY-NC-4.0 / Apache-2.0 | 46 MB | `--moirai2-path` |

On first use, the runner downloads the fixed snapshot. For offline use, prepare and verify the three model directories under `checkpoints/` on a connected machine, then transfer them together. Pass `--model-root checkpoints`, set `ORTHOBRIDGE_MODEL_ROOT`, or supply the single-model override in the table. Verification checks `config.json` and `model.safetensors` against `configs/paper_models.json`.

```bash
python scripts/download_forecasters.py --model-root checkpoints
python scripts/download_forecasters.py --model-root checkpoints --verify-only
```

Use separate environments for the reference PyTorch versions. Install the corresponding line inside each environment. In the Moirai environment, install the pinned uni2ts source after its runtime dependencies to avoid its legacy upstream version bounds.

```bash
python -m pip install ".[forecast]" "torch==2.5.1"   # Chronos-2
python -m pip install ".[forecast]" "torch==2.10.0"  # TimesFM 3.0 or Moirai-2
# Moirai-2 only
python -m pip install --no-deps "git+https://github.com/SalesforceAIResearch/uni2ts.git@cfd46d4510ed8896f263116f32928eede05b0a75"
```

## Reproducing the paper

Run commands from the checkout root and use an empty output directory for a new experiment. Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` for single-thread timing. Absolute timings depend on the host.

### Figures 1 and 4

Recompute the two ERCOT gaps, DTW matches, eight-donor bounds and decomposition fits on Seattle-Loop, Solar-1h and Exchange. `paper_examples.json` contains the repairs, plotted coordinates and fitted parameters.

```bash
python scripts/run_paper_examples.py --output-dir outputs/paper_examples
```

### Section 6.2 · Table 3, Figures 7 and 8a

The 20-dataset test evaluates 14 methods at rates 0.1–0.5, seeds 42–46, with block and tail masks. `summary_metrics.csv` contains the ranked main table, `rate_curves.csv` the rate curves, and `summary_metrics.json` the domain breakdown.

```bash
python scripts/run_imputation_benchmark.py --datasets principal20 --methods all14 --device cuda:0 --output-dir outputs/main
```

### Section 6.2 · Table 4

Compare UV, station-wide outages (MV-sync) and target-only outages (MV-target). See `mv_comparison_summary.csv` and `mv_per_dataset.csv`.

```bash
python scripts/run_multivariate_benchmark.py --datasets mv10 --methods all6 --views UV,MV-sync,MV-target --device cuda:0 --output-dir outputs/multivariate
```

### Section 6.3 · Table 5, Figure 8b

Compare both methods on identical two-anchor gaps. The `joint_bridge_paired` section of `summary_metrics.json` covers test and validation, including paired wins, ties and losses.

```bash
python scripts/run_imputation_benchmark.py --datasets principal20 --methods ortho_calibrated,joint_bridge --modes block --paired-joint-bridge --output-dir outputs/paired
```

### Section 6.3 · Table 6, Figures 8c–d and 9a–b

Run the six-dataset ablations and paired scan/tree timings, then the full 20-dataset auto-routing workload. See `ablation_efficiency_summary.json`, `timing_by_dataset.csv` and `auto_efficiency.json`.

```bash
python scripts/run_ablation_and_efficiency.py --output-dir outputs/ablation_efficiency
python scripts/run_imputation_benchmark.py --auto-efficiency --output-dir outputs/auto_routing
```

### Section 6.4 · Tables 7–8, Figures 9c–d

Train all imputation methods in the neural environment and compute repaired histories once. In each forecasting environment run the command for that model against the same output directory. Table 7 covers controlled outages across 20 datasets. Table 8 scores five naturally incomplete series at zero artificial masking.

```bash
python scripts/run_downstream_forecast.py --task both --methods all14 --prepare-only --device cuda:0 --output-dir outputs/downstream_forecast
python scripts/run_downstream_forecast.py --task both --methods all14 --forecasters chronos2 --use-prepared --model-root checkpoints --device cuda:0 --output-dir outputs/downstream_forecast
python scripts/run_downstream_forecast.py --task both --methods all14 --forecasters timesfm3 --use-prepared --model-root checkpoints --device cuda:0 --output-dir outputs/downstream_forecast
python scripts/run_downstream_forecast.py --task both --methods all14 --forecasters moirai2_small --use-prepared --model-root checkpoints --device cuda:0 --output-dir outputs/downstream_forecast
```

`controlled_forecast_summary.csv`, `natural_forecast_summary.csv` and `downstream_forecast_summary.json` summarize per-case metrics. The cross-model mean requires all three models. To run end to end in one compatible environment, omit `--use-prepared` and `--prepare-only`. `--task controlled` or `--task natural` selects a single table.

### Small CPU reproduction check

With `.[baselines]` installed, the following command runs one real test origin through the main pipeline. This check covers a single dataset and mask condition. See `configs/cold_start.json` for the clean-install recipe and expected output columns.

```bash
python scripts/run_imputation_benchmark.py --datasets exchange_rate --methods ortho_calibrated,linear,kdtree_knn --modes block --rates 0.1 --seeds 42 --max-origins 1 --output-dir outputs/cpu_smoke
```
