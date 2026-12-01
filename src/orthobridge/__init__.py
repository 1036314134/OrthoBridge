"""OrthoBridge: Drift-Free Orthogonal Gauss-Markov Bridging with Exact Indexing.

Public entry points cover three areas:
- Core imputation: ``OrthoBridgeIndex``, ``ortho_bridge_repair``, and the
  visible-only ``ortho_baseline``.
- Two-anchor control: ``JointBridgeIndex`` and ``joint_bridge_repair``.
- Benchmark protocol: dataset loading, deterministic masking, shrinkage
  calibration, raw-scale restoration, and error metrics.
"""

from .joint_bridge import BridgeRepairResult, JointBridgeIndex, joint_bridge_repair
from .ortho_bridge import (
    OrthoBridgeIndex,
    OrthoBridgeRepairResult,
    ortho_baseline,
    ortho_bridge_repair,
)
from .protocol import (
    DEFAULT_CALIBRATION_SHRINKAGES,
    MODES,
    RATES,
    TEST_SEEDS,
    PreparedMultivariateSeries,
    PreparedMultivariateWindow,
    PreparedSeries,
    PreparedWindow,
    calibrate_shrinkage,
    compute_metrics,
    load_benchmark_series,
    load_multivariate_series,
    make_masked_window,
    make_multivariate_masked_window,
    restore_raw_scale,
    select_shrinkage,
    training_starts,
)

__all__ = [
    "OrthoBridgeIndex",
    "OrthoBridgeRepairResult",
    "ortho_baseline",
    "ortho_bridge_repair",
    "JointBridgeIndex",
    "BridgeRepairResult",
    "joint_bridge_repair",
    "DEFAULT_CALIBRATION_SHRINKAGES",
    "MODES",
    "RATES",
    "TEST_SEEDS",
    "PreparedSeries",
    "PreparedWindow",
    "PreparedMultivariateSeries",
    "PreparedMultivariateWindow",
    "calibrate_shrinkage",
    "compute_metrics",
    "load_benchmark_series",
    "load_multivariate_series",
    "make_masked_window",
    "make_multivariate_masked_window",
    "restore_raw_scale",
    "select_shrinkage",
    "training_starts",
]
