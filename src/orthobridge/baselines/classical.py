"""Classical statistical and structured optimization imputation baselines.

Implemented baselines:
- ``linear_impute``: Piecewise linear interpolation with constant boundary hold.
- ``seasonal_impute``: Within-window phase average modulo ``period`` with linear fallback.
- ``HankelSoftImpute``: Delay-embedded nuclear-norm matrix completion (Soft-Impute).
- ``GraphLaplacianImputer``: Temporal + lag-P seasonal harmonic interpolation.

Every baseline preserves all originally observed entries bit-for-bit in float64.
"""

from __future__ import annotations

import warnings

import numpy as np


def linear_impute(values: np.ndarray, fallback_mean: float = 0.0) -> np.ndarray:
    """Fill missing entries by piecewise linear interpolation (constant at boundaries)."""
    arr = np.asarray(values, dtype=np.float64).copy()
    observed = np.flatnonzero(np.isfinite(arr))
    if observed.size == 0:
        return np.full(arr.shape, float(fallback_mean), dtype=np.float64)

    # np.interp linearly interpolates interior gaps and holds edge values outside [obs[0], obs[-1]].
    filled = np.interp(np.arange(arr.size), observed, arr[observed])
    filled[observed] = arr[observed]
    return filled


def seasonal_impute(values: np.ndarray, period: int = 1, fallback_mean: float = 0.0) -> np.ndarray:
    """Fill missing entries using the within-window mean at the same phase modulo ``period``.

    If a missing timestamp's phase has no observed occurrences inside the window,
    the linear interpolation fallback is retained at that coordinate.
    """
    arr = np.asarray(values, dtype=np.float64).copy()
    obs_mask = np.isfinite(arr)
    if obs_mask.all():
        return arr
    if not obs_mask.any():
        return np.full(arr.shape, float(fallback_mean), dtype=np.float64)

    result = linear_impute(arr, fallback_mean=fallback_mean)
    eff_period = max(1, int(period))
    phases = np.arange(arr.size) % eff_period
    missing = ~obs_mask

    for phase in np.unique(phases[missing]):
        same_phase_obs = obs_mask & (phases == phase)
        if same_phase_obs.any():
            result[missing & (phases == phase)] = float(np.mean(arr[same_phase_obs]))

    result[obs_mask] = arr[obs_mask]
    return result


class HankelSoftImpute:
    """Delay-embedded nuclear-norm matrix completion (Soft-Impute) for 1D windows.

    A 1D query of length ``L`` is embedded into a Hankel trajectory matrix of
    width ``W = min(embedding_dim, L // 2)``, completed via iterative singular
    value soft-thresholding, and projected back to 1D by anti-diagonal averaging.
    """

    def __init__(
        self,
        embedding_dim: int = 32,
        shrinkage: float = 0.1,
        max_iter: int = 2000,
        tol: float = 1e-4,
    ):
        self.embedding_dim = int(embedding_dim)
        self.shrinkage = float(shrinkage)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.center = 0.0
        self.scale = 1.0

    def fit(self, prefix: np.ndarray) -> "HankelSoftImpute":
        """Record normalization statistics from the chronological training prefix."""
        arr = np.asarray(prefix, dtype=np.float64).reshape(-1)
        self.center = float(np.nanmean(arr))
        self.scale = max(float(np.nanstd(arr)), 1e-6)
        return self

    def impute(self, query: np.ndarray) -> np.ndarray:
        """Complete missing coordinates in ``query`` via low-rank Hankel reconstruction."""
        raw = np.asarray(query, dtype=np.float64).reshape(-1).copy()
        obs = np.isfinite(raw)
        if obs.all():
            return raw

        norm = (raw - self.center) / self.scale
        width = min(self.embedding_dim, len(norm) // 2)

        # Build the trajectory (Hankel) matrix whose rows are contiguous length-width slices.
        matrix = np.lib.stride_tricks.sliding_window_view(norm, width).copy()
        m_obs = np.isfinite(matrix)
        known = np.where(m_obs, matrix, 0.0)
        estimate = np.zeros_like(known)

        # Iterative Soft-Impute: clamp observed entries, then shrink singular values.
        for _ in range(self.max_iter):
            filled = np.where(m_obs, known, estimate)
            left, singular, right = np.linalg.svd(filled, full_matrices=False)
            thresholded = np.maximum(singular - self.shrinkage, 0.0)
            updated = (left * thresholded) @ right

            rel_change = float(
                np.linalg.norm(updated - estimate) / max(1.0, float(np.linalg.norm(estimate)))
            )
            estimate = updated
            if rel_change <= self.tol:
                break

        # Reconstruct the 1D series by averaging all anti-diagonal occurrences of each timestamp.
        length = sum(estimate.shape) - 1
        total = np.zeros(length, dtype=np.float64)
        counts = np.zeros(length, dtype=np.float64)
        for col in range(estimate.shape[1]):
            total[col:col + estimate.shape[0]] += estimate[:, col]
            counts[col:col + estimate.shape[0]] += 1.0

        repaired = (total / counts) * self.scale + self.center
        repaired[obs] = raw[obs]
        return repaired


class GraphLaplacianImputer:
    """Harmonic interpolation on a graph combining lag-1 temporal and lag-P seasonal edges.

    Missing entries are solved as the Dirichlet harmonic extension ``L_MM x_M = -L_MO x_O``,
    minimizing the quadratic smoothness energy across adjacent and period-shifted timestamps.
    """

    def __init__(
        self,
        period: int = 1,
        temporal_weight: float = 1.0,
        seasonal_weight: float = 0.5,
    ):
        self.period = max(1, int(period))
        self.temporal_weight = float(temporal_weight)
        self.seasonal_weight = float(seasonal_weight)
        self.center = 0.0
        self.scale = 1.0

    def fit(self, prefix: np.ndarray) -> "GraphLaplacianImputer":
        """Record normalization statistics from the chronological training prefix."""
        arr = np.asarray(prefix, dtype=np.float64).reshape(-1)
        self.center = float(np.nanmean(arr))
        self.scale = max(float(np.nanstd(arr)), 1e-6)
        return self

    def impute(self, query: np.ndarray) -> np.ndarray:
        """Solve the sparse Laplacian linear system for all missing entries in ``query``."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components, laplacian
        from scipy.sparse.linalg import spsolve

        raw = np.asarray(query, dtype=np.float64).reshape(-1).copy()
        obs_mask = np.isfinite(raw)
        if obs_mask.all():
            return raw

        norm = (raw - self.center) / self.scale
        n = len(norm)
        rows, cols, weights = [], [], []

        def add_edge(u: int, v: int, w: float) -> None:
            rows.extend((u, v))
            cols.extend((v, u))
            weights.extend((w, w))

        # Connect immediate neighbors (lag 1) and, when periodic, same-phase neighbors (lag P).
        lags = [(1, self.temporal_weight)]
        if self.period > 1 and self.seasonal_weight > 0.0:
            lags.append((self.period, self.seasonal_weight))
        for lag, weight in lags:
            for t in range(max(0, n - lag)):
                add_edge(t, t + lag, weight)

        adj = coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()
        observed = np.flatnonzero(obs_mask)
        missing = np.flatnonzero(~obs_mask)

        # Every connected component with missing nodes needs at least one observed boundary node
        # so the restricted Laplacian L[missing, missing] is strictly positive definite.
        _, labels = connected_components(adj, directed=False)
        anchored = set(labels[observed].tolist())
        if any(comp not in anchored for comp in labels[missing]):
            raise ValueError("Graph contains an unanchored missing component")

        op = laplacian(adj).tocsr()
        system = op[missing][:, missing].tocsc()
        rhs = -(op[missing][:, observed] @ norm[observed])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sol = np.asarray(spsolve(system, rhs), dtype=np.float64).reshape(-1)

        out = norm.copy()
        out[missing] = sol
        repaired = out * self.scale + self.center
        repaired[obs_mask] = raw[obs_mask]
        return repaired
