"""Evaluation protocol: dataset loading, deterministic masking, calibration, and metrics.

All benchmark series follow a strict chronological 70% / 10% / 20% split:
- Training prefix: ``[0, train_end)``, with donor/model fitting restricted to
  ``[0, fit_end)`` where ``fit_end = train_end - WINDOW_LENGTH`` so no donor
  window crosses into validation or test timestamps.
- Validation split: ``[train_end, validation_end)``
- Test split: ``[validation_end, T)``
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

from .ortho_bridge import OrthoBridgeIndex

# ---------------------------------------------------------------------------
# Benchmark Protocol Constants
# ---------------------------------------------------------------------------

WINDOW_LENGTH = 512
FORECAST_HORIZON = 96
MODES = ("point", "block", "tail")
RATES = (0.1, 0.2, 0.3, 0.4, 0.5)
TEST_SEEDS = (42, 43, 44, 45, 46)
VALIDATION_SEED = 42
VALIDATION_MASK_SEED = 20261010

# Frozen shrinkage defaults calibrated on the training prefix for the three
# gap-geometry classes: short gaps (<= 8 steps), long interior gaps, and long
# boundary (leading or trailing) gaps.
DEFAULT_CALIBRATION_SHRINKAGES = {
    "short": 0.25,
    "long_internal": 0.75,
    "long_edge": 1.0,
}


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PreparedSeries:
    """Loaded univariate benchmark series together with leakage-free split metadata."""

    dataset_id: str
    paper_name: str
    domain: str
    period: int
    series: np.ndarray                 # Full raw series (read-only float64)
    bank: np.ndarray                   # Normalized complete donor windows [N, L]
    center: float                      # Training-prefix mean for repair normalization
    repair_scale: float                # Training-prefix std for repair normalization
    score_scale: float                 # Full training-split std for NMAE/NMSE scaling
    donor_starts: np.ndarray           # Start indices of complete donor windows
    all_training_starts: np.ndarray    # Start indices of training windows (>= 16 finite pts)
    fit_end: int                       # Last exclusive index allowed during model fitting
    train_end: int                     # End of the 70% training split
    validation_end: int                # End of the 80% train+validation prefix
    validation_origins: tuple[int, ...]
    test_origins: tuple[int, ...]
    metadata: dict


@dataclass(frozen=True)
class PreparedWindow:
    """A single 512-step evaluation window with deterministic artificial masking."""

    origin: int
    split: str
    mode: str
    rate: float
    seed: int
    mask_seed: int
    inference_seed: int
    normalized_masked: np.ndarray      # Masked query normalized by (center, repair_scale)
    raw_masked: np.ndarray             # Masked query in original units (NaN at hidden slots)
    truth: np.ndarray                  # Unmasked ground-truth window in original units
    hidden: np.ndarray                 # Boolean mask of artificially hidden coordinates
    observed: np.ndarray               # Boolean mask of finite coordinates in raw_masked


@dataclass(frozen=True)
class PreparedMultivariateSeries:
    """Loaded multichannel benchmark series (target at column 0) with split metadata."""

    dataset_id: str
    paper_name: str
    domain: str
    period: int
    channel_names: tuple[str, ...]
    mv_series: np.ndarray              # Full raw [T, C] series (target at column 0)
    univariate: PreparedSeries         # Paired univariate target representation


@dataclass(frozen=True)
class PreparedMultivariateWindow:
    """A 512-step multichannel evaluation window under MV-sync or MV-target masking."""

    origin: int
    split: str
    mode: str
    rate: float
    seed: int
    view: str                          # "MV-sync" or "MV-target"
    mask_seed: int
    inference_seed: int
    raw_mv_masked: np.ndarray          # Masked [512, C] query in original units
    raw_target_masked: np.ndarray      # Masked [512] target query (column 0)
    target_truth: np.ndarray           # Unmasked [512] target truth in original units
    hidden: np.ndarray                 # Boolean [512] artificial target mask
    observed_mv: np.ndarray            # Boolean [512, C] finite mask on raw_mv_masked


# ---------------------------------------------------------------------------
# Deterministic Seeding & Mask Generation
# ---------------------------------------------------------------------------

def _json_digest(value) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable payload."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_seed(*parts) -> int:
    """Derive a reproducible 32-bit integer seed from arbitrary JSON-serializable keys."""
    return int(_json_digest(parts)[:8], 16)


def evaluation_mask_seed(
    meta: dict,
    origin: int,
    mode: str,
    rate: float,
    seed: int,
    split: str,
) -> int:
    """Derive the reproducible RNG seed used to mask one evaluation window."""
    # Validation always uses a single frozen mask seed regardless of caller seed.
    effective_seed = int(seed) if split == "test" else VALIDATION_MASK_SEED
    parts = (
        meta["resource_id"],
        meta["source_record_key"],
        int(meta["channel_index"]),
        int(origin),
        mode,
        float(rate),
        effective_seed,
    )
    return int(_json_digest(parts)[:15], 16)


def evaluation_axes(modes_arg: str, rates_arg: str, seeds_arg: str, max_origins: int | None):
    """Validate the axes used to average quality metrics in bounded and full runs."""
    modes = [v.strip() for v in modes_arg.split(",")]
    rates = [float(v) for v in rates_arg.split(",")]
    seeds = [int(v) for v in seeds_arg.split(",")]
    if any(not axis or len(axis) != len(set(axis)) for axis in (modes, rates, seeds)):
        raise ValueError("Provide a nonempty list of distinct values for each evaluation axis")
    if any(mode not in MODES for mode in modes) or any(not 0 < rate < 1 for rate in rates):
        raise ValueError("Use point/block/tail modes and quality rates strictly between 0 and 1")
    if max_origins is not None and max_origins < 1:
        raise ValueError("--max-origins must be positive")
    return modes, rates, seeds


def training_starts(
    target: np.ndarray,
    fit_end: int,
    window_length: int = WINDOW_LENGTH,
) -> list[int]:
    """Select up to 512 evenly spaced training window starts inside ``[0, fit_end)``.

    A start index is eligible when its ``window_length`` span contains at least
    16 finite observations.
    """
    finite = np.isfinite(np.asarray(target).reshape(-1)[:fit_end])
    counts = np.r_[0, np.cumsum(finite, dtype=np.int64)]
    eligible = np.flatnonzero(counts[window_length:] - counts[:-window_length] >= 16)
    if len(eligible) > 512:
        # Subsample uniformly across the training prefix to cap bank size at 512.
        sample_positions = np.floor(np.linspace(0, len(eligible) - 1, 512)).astype(int)
        eligible = eligible[sample_positions]
    return eligible.tolist()


def mask_target(values: np.ndarray, mode: str, rate: float, seed: int) -> np.ndarray:
    """Generate a boolean mask hiding a ``rate`` fraction of finite entries in ``values``.

    Supported modes:
    - ``"point"``: uniformly sampled individual observed coordinates.
    - ``"block"``: a single contiguous span over the sequence of observed indices.
    - ``"tail"``: the final ``count`` observed coordinates at the right boundary.
    """
    values = np.asarray(values)
    if values.ndim != 1 or mode not in MODES or not 0.0 <= rate <= 1.0:
        raise ValueError("Invalid target mask parameters")

    observed = np.flatnonzero(np.isfinite(values))
    # Round-half-up count of observed entries to hide.
    count = int(np.floor(rate * len(observed) + 0.5))
    hidden = np.zeros(values.shape, dtype=bool)

    if count:
        rng = np.random.default_rng(seed)
        if mode == "point":
            chosen = rng.choice(observed, count, replace=False)
        elif mode == "block":
            start = int(rng.integers(0, len(observed) - count + 1))
            chosen = observed[start:start + count]
        else:
            chosen = observed[-count:]
        hidden[chosen] = True
    return hidden


# ---------------------------------------------------------------------------
# Dataset Loading & Window Preparation
# ---------------------------------------------------------------------------

def default_data_dir() -> Path:
    """Locate the benchmark files in a source checkout or the current repository."""
    checkout = Path(__file__).resolve().parents[2] / "data"
    if (checkout / "datasets_metadata.json").is_file():
        return checkout
    return Path.cwd() / "data"


def load_benchmark_series(
    dataset_key: str,
    data_dir: str | Path | None = None,
) -> PreparedSeries:
    """Load a benchmark series by dataset ID or paper name and build its donor bank."""
    root = Path(data_dir) if data_dir is not None else default_data_dir()
    meta_path = root / "datasets_metadata.json"
    archive_path = root / "orthobridge_datasets_uv512.npz"
    if not meta_path.is_file() or not archive_path.is_file():
        raise FileNotFoundError(
            f"Missing dataset archive or metadata in {root}. Expected "
            f"{archive_path.name} and {meta_path.name}."
        )

    catalog = json.loads(meta_path.read_text(encoding="utf-8"))
    by_key = {}
    for item in catalog["datasets"]:
        by_key[item["dataset_id"]] = item
        by_key[item["paper_name"]] = item
        by_key[item["paper_name"].lower()] = item
    if dataset_key not in by_key:
        raise KeyError(f"Unknown dataset {dataset_key!r}")

    meta = by_key[dataset_key]
    dataset_id = meta["dataset_id"]
    with np.load(archive_path, allow_pickle=False) as archive:
        raw = np.asarray(archive[dataset_id], dtype=np.float64).reshape(-1).copy()

    # Chronological 70/10/20 boundaries.
    series_len = len(raw)
    train_end = int(np.floor(0.7 * series_len))
    validation_end = int(np.floor(0.8 * series_len))
    fit_end = train_end - WINDOW_LENGTH

    # Extract candidate training starts; retain only completely finite windows as donors.
    starts = training_starts(raw, fit_end)
    donors = [s for s in starts if np.isfinite(raw[s:s + WINDOW_LENGTH]).all()]

    # Normalization statistics come strictly from the training split.
    prefix = raw[:fit_end]
    center = float(np.nanmean(prefix))
    repair_scale = max(float(np.nanstd(prefix)), 1e-6)
    finite_train = raw[:train_end][np.isfinite(raw[:train_end])]
    score_scale = max(float(np.std(finite_train)), 1e-6)

    bank = (
        np.stack([(raw[s:s + WINDOW_LENGTH] - center) / repair_scale for s in donors])
        if donors
        else np.empty((0, WINDOW_LENGTH), dtype=np.float64)
    )
    for arr in (raw, bank):
        arr.flags.writeable = False

    return PreparedSeries(
        dataset_id=dataset_id,
        paper_name=meta["paper_name"],
        domain=meta["domain"],
        period=int(meta["period"]),
        series=raw,
        bank=bank,
        center=center,
        repair_scale=repair_scale,
        score_scale=score_scale,
        donor_starts=np.asarray(donors, dtype=np.int64),
        all_training_starts=np.asarray(starts, dtype=np.int64),
        fit_end=fit_end,
        train_end=train_end,
        validation_end=validation_end,
        validation_origins=tuple(int(o) for o in meta["validation_origins"]),
        test_origins=tuple(int(o) for o in meta["test_origins"]),
        metadata=meta,
    )


def make_masked_window(
    prepared: PreparedSeries,
    origin: int,
    mode: str,
    rate: float,
    seed: int = 42,
    split: str = "test",
) -> PreparedWindow:
    """Slice the 512-step window ending at ``origin`` and apply deterministic masking."""
    if origin < WINDOW_LENGTH or origin > len(prepared.series):
        raise ValueError("Origin out of series bounds")

    truth = prepared.series[origin - WINDOW_LENGTH:origin].copy()
    mask_seed = evaluation_mask_seed(prepared.metadata, origin, mode, rate, seed, split)
    inference_seed = stable_seed(
        "inference",
        prepared.metadata["array_id"],
        split,
        int(origin),
        mode,
        float(rate),
        int(seed),
    )

    hidden = mask_target(truth, mode, rate, mask_seed)
    raw_masked = truth.copy()
    raw_masked[hidden] = np.nan
    observed = np.isfinite(raw_masked)
    normalized = (raw_masked - prepared.center) / prepared.repair_scale

    for arr in (normalized, raw_masked, truth, hidden, observed):
        arr.flags.writeable = False

    return PreparedWindow(
        origin=int(origin),
        split=split,
        mode=mode,
        rate=float(rate),
        seed=int(seed),
        mask_seed=mask_seed,
        inference_seed=inference_seed,
        normalized_masked=normalized,
        raw_masked=raw_masked,
        truth=truth,
        hidden=hidden,
        observed=observed,
    )


def load_multivariate_series(
    dataset_key: str,
    data_dir: str | Path | None = None,
) -> PreparedMultivariateSeries:
    """Load one of the 10 multichannel benchmark series alongside its paired UV target."""
    root = Path(data_dir) if data_dir is not None else default_data_dir()
    univariate = load_benchmark_series(dataset_key, root)
    meta = univariate.metadata
    if not meta.get("in_multivariate_10", False):
        raise ValueError(f"Dataset {univariate.dataset_id!r} is not part of the 10-dataset MV panel")

    mv_archive_path = root / "orthobridge_datasets_mv512.npz"
    if not mv_archive_path.is_file():
        raise FileNotFoundError(
            f"Missing multivariate archive in {root}. Expected {mv_archive_path.name}."
        )

    with np.load(mv_archive_path, allow_pickle=False) as archive:
        mv_raw = np.asarray(archive[univariate.dataset_id], dtype=np.float64).copy(order="C")

    if mv_raw.ndim != 2 or mv_raw.shape[0] != len(univariate.series):
        raise ValueError(f"Invalid multivariate shape {mv_raw.shape} for {univariate.dataset_id!r}")
    if not np.array_equal(mv_raw[:, 0].view(np.uint64), univariate.series.view(np.uint64)):
        raise ValueError(f"Target column 0 of {univariate.dataset_id!r} differs from UV archive")

    mv_raw.flags.writeable = False
    channel_names = tuple(meta.get("mv_channel_names", [f"ch_{i}" for i in range(mv_raw.shape[1])]))
    return PreparedMultivariateSeries(
        dataset_id=univariate.dataset_id,
        paper_name=univariate.paper_name,
        domain=univariate.domain,
        period=univariate.period,
        channel_names=channel_names,
        mv_series=mv_raw,
        univariate=univariate,
    )


def make_multivariate_masked_window(
    prepared: PreparedMultivariateSeries,
    origin: int,
    mode: str,
    rate: float,
    seed: int = 42,
    split: str = "test",
    view: str = "MV-sync",
) -> PreparedMultivariateWindow:
    """Slice a 512-step multichannel window and apply MV-sync or MV-target masking."""
    if view not in ("MV-sync", "MV-target"):
        raise ValueError(f"Unsupported multivariate view {view!r}; expected 'MV-sync' or 'MV-target'")

    uv_win = make_masked_window(
        prepared.univariate, origin=origin, mode=mode, rate=rate, seed=seed, split=split
    )
    raw_mv_masked = prepared.mv_series[origin - WINDOW_LENGTH:origin].copy()
    if view == "MV-sync":
        raw_mv_masked[uv_win.hidden, :] = np.nan
    else:
        raw_mv_masked[uv_win.hidden, 0] = np.nan

    observed_mv = np.isfinite(raw_mv_masked)
    raw_target_masked = raw_mv_masked[:, 0].copy()
    for arr in (raw_mv_masked, raw_target_masked, observed_mv):
        arr.flags.writeable = False

    return PreparedMultivariateWindow(
        origin=uv_win.origin,
        split=uv_win.split,
        mode=uv_win.mode,
        rate=uv_win.rate,
        seed=uv_win.seed,
        view=view,
        mask_seed=uv_win.mask_seed,
        inference_seed=uv_win.inference_seed,
        raw_mv_masked=raw_mv_masked,
        raw_target_masked=raw_target_masked,
        target_truth=uv_win.truth,
        hidden=uv_win.hidden,
        observed_mv=observed_mv,
    )


def restore_raw_scale(
    normalized_repaired: np.ndarray,
    normalized_query: np.ndarray,
    raw_masked: np.ndarray,
    center: float,
    repair_scale: float,
) -> np.ndarray:
    """Invert normalization while asserting bit-for-bit preservation of observed entries."""
    obs = np.isfinite(normalized_query)
    if not np.isfinite(normalized_repaired).all():
        raise ValueError("Nonfinite normalized repair")
    if not np.array_equal(normalized_repaired[obs].view("u8"), normalized_query[obs].view("u8")):
        raise ValueError("Imputer modified observed coordinates in normalized space")

    values = normalized_repaired * repair_scale + center
    # Copy raw observed values directly so de-normalization rounding cannot alter them.
    values[obs] = raw_masked[obs]
    return values


# ---------------------------------------------------------------------------
# Geometry-Conditioned Shrinkage Calibration
# ---------------------------------------------------------------------------

def _gap_geometry(raw_masked: np.ndarray) -> str:
    """Classify a query window into short, long_internal, or long_edge."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.isnan(raw_masked), False])).reshape(-1, 2)
    if not len(edges):
        return "short"

    if int(np.max(edges[:, 1] - edges[:, 0])) <= 8:
        return "short"
    if np.isnan(raw_masked[0]) or np.isnan(raw_masked[-1]):
        return "long_edge"
    return "long_internal"


def select_shrinkage(
    raw_masked: np.ndarray,
    shrinkage_map: dict[str, float] | None = None,
) -> float:
    """Look up the shrinkage factor ``lambda`` for a query's dominant missing-gap geometry."""
    mapping = DEFAULT_CALIBRATION_SHRINKAGES if shrinkage_map is None else shrinkage_map
    return float(mapping[_gap_geometry(raw_masked)])


def calibrate_shrinkage(
    series_list: list[PreparedSeries],
    grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    seed: int = 20261030,
) -> dict[str, float]:
    """Calibrate shrinkage per gap geometry strictly within each series' training prefix.

    For each calibration origin near the end of ``[0, fit_end)``, only strictly
    earlier complete donor windows are indexed, mirroring causal deployment.
    """
    # losses[geometry][lambda][dataset_id] -> list of NMAE scores
    losses: dict[str, dict[float, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    for prep in series_list:
        train_prefix = prep.series[:prep.fit_end]
        for offset in (512, 0):
            origin = len(train_prefix) - offset
            if origin < WINDOW_LENGTH:
                continue
            # Restrict donors to windows that finish before the calibration window begins.
            earlier = prep.donor_starts[prep.donor_starts + WINDOW_LENGTH <= origin - WINDOW_LENGTH]
            if len(earlier) < 1:
                continue

            sub_prefix = train_prefix[:origin - WINDOW_LENGTH]
            finite_sub = sub_prefix[np.isfinite(sub_prefix)]
            if sub_prefix.size < WINDOW_LENGTH or finite_sub.size < 2:
                continue
            center = float(finite_sub.mean())
            scale = max(float(finite_sub.std()), 1e-6)
            bank = np.stack([(train_prefix[st:st + WINDOW_LENGTH] - center) / scale for st in earlier])
            index = OrthoBridgeIndex(bank, period=prep.period)

            truth = train_prefix[origin - WINDOW_LENGTH:origin].copy()
            if np.isfinite(truth).sum() < 16:
                continue

            for mode in ("point", "block", "tail"):
                for rate in (0.1, 0.3, 0.5):
                    digest = _json_digest([
                        "ortho-bridge-full-block-tail-v1",
                        "train_calibration",
                        prep.metadata["array_id"],
                        int(origin),
                        mode,
                        float(rate),
                        int(seed),
                    ])
                    m_seed = int(digest[:15], 16)
                    hidden = mask_target(truth, mode, rate, m_seed)
                    if not hidden.any():
                        continue
                    raw_query = truth.copy()
                    raw_query[hidden] = np.nan
                    if not np.isfinite(raw_query).any():
                        continue

                    geometry = _gap_geometry(raw_query)
                    norm_query = (raw_query - center) / scale
                    base = index.repair(norm_query, shrinkage=0.0).values
                    full = index.repair(norm_query, shrinkage=1.0, backend="scan").values
                    missing = np.isnan(norm_query)
                    for lam in grid:
                        lam_f = float(lam)
                        blend = norm_query.copy()
                        blend[missing] = (
                            base[missing]
                            if lam_f == 0.0
                            else full[missing]
                            if lam_f == 1.0
                            else base[missing] + lam_f * (full[missing] - base[missing])
                        )
                        restored = restore_raw_scale(blend, norm_query, raw_query, center, scale)
                        nmae = float(np.mean(np.abs(restored[hidden] - truth[hidden]) / prep.score_scale))
                        losses[geometry][lam_f][prep.dataset_id].append(nmae)

    # Select the lambda minimizing equal-dataset mean NMAE (breaking ties by smaller lambda).
    chosen = dict(DEFAULT_CALIBRATION_SHRINKAGES)
    for geometry, by_lambda in losses.items():
        scores = {
            lam: statistics.fmean(statistics.fmean(vals) for vals in by_ds.values())
            for lam, by_ds in by_lambda.items()
            if by_ds
        }
        if scores:
            chosen[geometry] = min(scores, key=lambda lam: (scores[lam], lam))
    return chosen


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    values: np.ndarray,
    truth: np.ndarray,
    hidden: np.ndarray,
    score_scale: float,
) -> dict[str, float]:
    """Compute MAE, MSE, NMAE, and NMSE over the artificially hidden coordinates."""
    err = np.asarray(values, dtype=np.float64)[hidden] - np.asarray(truth, dtype=np.float64)[hidden]
    if err.size == 0 or not np.isfinite(err).all():
        raise ValueError("Invalid evaluation support or nonfinite error")
    scale = max(float(score_scale), 1e-6)
    return {
        "mae": float(np.mean(np.abs(err))),
        "mse": float(np.mean(err ** 2)),
        "nmae": float(np.mean(np.abs(err) / scale)),
        "nmse": float(np.mean((err / scale) ** 2)),
    }
