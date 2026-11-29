"""Unified registry for OrthoBridge, its ablation variants, JointBridge, and 13 baselines.

Every method returned by ``build_fitted_method`` is fitted strictly on the
chronological training prefix of a ``PreparedSeries`` and exposes a uniform
callable ``(raw_masked_window, request_seed) -> (repaired_window, diagnostics)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..joint_bridge import JointBridgeIndex
from ..ortho_bridge import OrthoBridgeIndex
from ..protocol import (
    DEFAULT_CALIBRATION_SHRINKAGES,
    PreparedSeries,
    restore_raw_scale,
    select_shrinkage,
)
from .classical import GraphLaplacianImputer, HankelSoftImpute, linear_impute, seasonal_impute
from .neural import NEURAL_METHODS, NeuralBaselineImputer
from .retrieval import retrieval_impute

# The 14 methods evaluated in the main 20-dataset benchmark (Sections 6.2 & 6.3).
PAPER_14_METHODS = (
    "ortho_calibrated",
    "linear",
    "seasonal",
    "hankel_softimpute",
    "graph_laplacian",
    "observed_knn",
    "kdtree_knn",
    "seasonal_knn",
    "brits",
    "csdi",
    "saits",
    "imputeformer",
    "timemixer",
    "helix",
)

# Progressive OrthoBridge ablation ladder evaluated in Section 6.4:
#   1. ortho_base:       visible-only ANOVA-EB + OU bridge baseline (shrinkage=0)
#   2. ortho_top1_hard:  single hard-anchored donor (window=1, decay=0, k=1)
#   3. ortho_fixed:      soft-anchored multi-donor ensemble with fixed shrinkage=0.75
#   4. ortho_calibrated: full method with geometry-calibrated shrinkage
ABLATION_METHODS = (
    "ortho_base",
    "ortho_top1_hard",
    "ortho_fixed",
    "ortho_calibrated",
)

ALL_SUPPORTED_METHODS = PAPER_14_METHODS + (
    "ortho_base",
    "ortho_top1_hard",
    "ortho_fixed",
    "joint_bridge",
)


@dataclass
class FittedMethod:
    """Container pairing a method name with its fitted imputation callable."""

    name: str
    impute_fn: Callable[[np.ndarray, int], tuple[np.ndarray, dict]]


def build_fitted_method(
    method: str,
    prepared: PreparedSeries,
    *,
    backend: str = "auto",
    shrinkage_map: dict[str, float] | None = None,
    device: str = "cpu",
    neural_epochs: int = 50,
    seed: int = 42,
) -> FittedMethod:
    """Fit and return a ready-to-query imputer strictly from ``prepared``'s training prefix.

    Parameters
    ----------
    method:
        Identifier from ``ALL_SUPPORTED_METHODS``.
    prepared:
        Chronologically split benchmark series providing the training prefix,
        complete donor bank, and normalization statistics.
    backend:
        Search backend passed to ``OrthoBridgeIndex`` (``"auto"``, ``"tree"``,
        or ``"scan"``) or ``JointBridgeIndex``.
    shrinkage_map:
        Optional geometry-to-shrinkage lookup table for ``ortho_calibrated``.
    device, neural_epochs, seed:
        Training settings forwarded to deep neural baselines.
    """
    if method not in ALL_SUPPORTED_METHODS:
        raise ValueError(f"Unknown method: {method!r}")

    prefix = prepared.series[:prepared.fit_end]
    center, repair_scale = prepared.center, prepared.repair_scale

    # --- OrthoBridge & ablation variants ---
    if method in ("ortho_base", "ortho_top1_hard", "ortho_fixed", "ortho_calibrated"):
        index = OrthoBridgeIndex(prepared.bank, period=prepared.period)

        def _run_ortho(raw_masked: np.ndarray, _req_seed: int = 42):
            norm_query = (raw_masked - center) / repair_scale
            if method == "ortho_base":
                rep = index.repair(norm_query, shrinkage=0.0, backend=backend)
            elif method == "ortho_top1_hard":
                rep = index.repair(
                    norm_query,
                    anchor_window=1,
                    anchor_decay=0.0,
                    k_pairs=1,
                    k=1,
                    shrinkage=0.75,
                    backend=backend,
                )
            elif method == "ortho_fixed":
                rep = index.repair(norm_query, shrinkage=0.75, backend=backend)
            else:
                shrinkage = select_shrinkage(
                    raw_masked, shrinkage_map or DEFAULT_CALIBRATION_SHRINKAGES
                )
                rep = index.repair(norm_query, shrinkage=shrinkage, backend=backend)
            repaired = restore_raw_scale(rep.values, norm_query, raw_masked, center, repair_scale)
            return repaired, rep.diagnostics

        return FittedMethod(method, _run_ortho)

    # --- Hard-anchored two-donor control (internal gaps only) ---
    if method == "joint_bridge":
        jb_index = JointBridgeIndex(prepared.bank)

        def _run_joint_bridge(raw_masked: np.ndarray, _req_seed: int = 42):
            norm_query = (raw_masked - center) / repair_scale
            jb_backend = "tree" if backend != "scan" else "scan"
            rep = jb_index.repair(norm_query, backend=jb_backend)
            repaired = restore_raw_scale(rep.values, norm_query, raw_masked, center, repair_scale)
            return repaired, rep.diagnostics

        return FittedMethod(method, _run_joint_bridge)

    # --- Classical statistical & optimization baselines ---
    if method == "linear":
        return FittedMethod(method, lambda q, _s=42: (linear_impute(q, fallback_mean=center), {}))

    if method == "seasonal":
        return FittedMethod(
            method,
            lambda q, _s=42: (seasonal_impute(q, period=prepared.period, fallback_mean=center), {}),
        )

    if method == "hankel_softimpute":
        model = HankelSoftImpute().fit(prefix)
        return FittedMethod(method, lambda q, _s=42: (model.impute(q), {}))

    if method == "graph_laplacian":
        model = GraphLaplacianImputer(period=prepared.period).fit(prefix)
        return FittedMethod(method, lambda q, _s=42: (model.impute(q), {}))

    # --- Historical donor retrieval baselines ---
    if method in ("observed_knn", "kdtree_knn", "seasonal_knn"):
        def _run_retrieval(raw_masked: np.ndarray, _req_seed: int = 42):
            norm_query = (raw_masked - center) / repair_scale
            rep = retrieval_impute(norm_query, prepared.bank, method, period=prepared.period)
            return restore_raw_scale(rep, norm_query, raw_masked, center, repair_scale), {}

        return FittedMethod(method, _run_retrieval)

    # --- Deep neural imputation baselines ---
    if method in NEURAL_METHODS:
        net = NeuralBaselineImputer(
            method, epochs=neural_epochs, device=device, seed=seed
        ).fit(prefix, prepared.all_training_starts)
        return FittedMethod(method, lambda q, req_s=42: (net.impute(q, request_seed=req_s), {}))

    raise AssertionError(f"Unhandled method {method}")
