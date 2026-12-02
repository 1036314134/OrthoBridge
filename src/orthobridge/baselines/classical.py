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
        else:
            raise RuntimeError(f"Hankel-SoftImpute did not converge within {self.max_iter} iterations")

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
    """Harmonic interpolation on a graph combining temporal, seasonal, and peer-channel edges.

    Supports both univariate ``[L]`` windows and multivariate ``[L, C]`` windows.
    When fitted with ``joint=True`` on a multichannel prefix, positive pairwise
    training correlations above ``corr_threshold`` induce squared-Pearson top-k
    cross-channel edges at each timestamp alongside lag-1 and lag-P temporal edges.
    """

    def __init__(
        self,
        period: int = 1,
        *,
        joint: bool | None = None,
        temporal_weight: float = 1.0,
        seasonal_weight: float = 0.5,
        channel_weight: float = 1.0,
        corr_threshold: float = 0.3,
        graph_k: int = 4,
        min_pair_observations: int = 8,
        max_graph_nodes: int = 65536,
        solver_tolerance: float = 1e-8,
    ):
        self.period = max(1, int(period))
        self.joint = joint
        self.temporal_weight = float(temporal_weight)
        self.seasonal_weight = float(seasonal_weight)
        self.channel_weight = float(channel_weight)
        self.corr_threshold = float(corr_threshold)
        self.graph_k = int(graph_k)
        self.min_pair_observations = int(min_pair_observations)
        self.max_graph_nodes = int(max_graph_nodes)
        self.solver_tolerance = float(solver_tolerance)
        self.channels = 1
        self.center = np.zeros(1, dtype=np.float64)
        self.scale = np.ones(1, dtype=np.float64)
        self.peer_edges: list[tuple[int, int, float]] = []
        self._graph_cache: dict[int, tuple] = {}

    def fit(self, prefix: np.ndarray) -> "GraphLaplacianImputer":
        """Fit per-channel normalization and (when multichannel) peer correlation edges."""
        raw = np.asarray(prefix, dtype=np.float64)
        values = raw.reshape(-1, 1) if raw.ndim == 1 else raw
        if values.ndim != 2 or min(values.shape) < 1:
            raise ValueError("Expected a 1D or 2D training prefix")

        self.channels = int(values.shape[1])
        self.center = np.nanmean(values, axis=0)
        self.scale = np.maximum(np.nanstd(values, axis=0), 1e-6)
        norm = (values - self.center) / self.scale
        self.peer_edges = []
        self._graph_cache.clear()

        use_joint = (self.channels > 1) if self.joint is None else bool(self.joint)
        if use_joint and self.channels > 1:
            weights = np.zeros((self.channels, self.channels), dtype=np.float64)
            for left in range(self.channels):
                for right in range(left + 1, self.channels):
                    visible = np.isfinite(norm[:, left]) & np.isfinite(norm[:, right])
                    if int(visible.sum()) < self.min_pair_observations:
                        continue
                    a, b = norm[visible, left], norm[visible, right]
                    if np.std(a) == 0.0 or np.std(b) == 0.0:
                        continue
                    corr = float(np.corrcoef(a, b)[0, 1])
                    if np.isfinite(corr) and corr > self.corr_threshold:
                        weights[left, right] = weights[right, left] = corr ** 2

            chosen = np.zeros_like(weights, dtype=bool)
            for ch in range(self.channels):
                peers = sorted(range(self.channels), key=lambda d: (-weights[ch, d], d))
                for peer in peers[:self.graph_k]:
                    if weights[ch, peer] > 0.0:
                        chosen[ch, peer] = True
            chosen |= chosen.T
            if self.channel_weight > 0.0:
                self.peer_edges = [
                    (i, j, float(weights[i, j] * self.channel_weight))
                    for i in range(self.channels)
                    for j in range(i + 1, self.channels)
                    if chosen[i, j]
                ]
        return self

    def _adjacency(self, length: int):
        """Construct the sparse node adjacency over ``length * self.channels`` nodes."""
        from scipy.sparse import coo_matrix

        nodes = length * self.channels
        if nodes > self.max_graph_nodes:
            raise ValueError("Graph exceeds max_graph_nodes")

        rows, cols, weights = [], [], []

        def add_edge(u: int, v: int, w: float) -> None:
            rows.extend((u, v))
            cols.extend((v, u))
            weights.extend((w, w))

        lags = [(1, self.temporal_weight)]
        if self.period > 1:
            lags.append((self.period, self.seasonal_weight))
        for lag, weight in lags:
            if weight > 0.0:
                for t in range(max(0, length - lag)):
                    for ch in range(self.channels):
                        add_edge(t * self.channels + ch, (t + lag) * self.channels + ch, weight)
        for left, right, weight in self.peer_edges:
            for t in range(length):
                add_edge(t * self.channels + left, t * self.channels + right, weight)

        return coo_matrix((weights, (rows, cols)), shape=(nodes, nodes)).tocsr()

    def impute(self, query: np.ndarray) -> np.ndarray:
        """Solve the sparse Laplacian linear system for all missing entries in ``query``."""
        from scipy.sparse.csgraph import connected_components, laplacian
        from scipy.sparse.linalg import spsolve

        raw_in = np.asarray(query, dtype=np.float64)
        was_1d = raw_in.ndim == 1
        raw = raw_in.reshape(-1, 1).copy() if was_1d else raw_in.copy()
        if raw.ndim != 2 or raw.shape[1] != self.channels:
            raise ValueError(f"Expected query with {self.channels} channel(s), got shape {raw_in.shape}")

        obs_mask = np.isfinite(raw)
        if obs_mask.all():
            return raw[:, 0] if was_1d else raw

        norm = (raw - self.center) / self.scale
        length = len(norm)
        if length not in self._graph_cache:
            adj = self._adjacency(length)
            _, comp_labels = connected_components(adj, directed=False)
            op = laplacian(adj).tocsr()
            self._graph_cache[length] = (comp_labels, op)
        labels, op = self._graph_cache[length]

        flat = norm.ravel()
        observed = np.flatnonzero(np.isfinite(flat))
        missing = np.flatnonzero(np.isnan(flat))

        anchored = set(labels[observed].tolist())
        if any(comp not in anchored for comp in labels[missing]):
            raise ValueError("Graph contains an unanchored missing component")

        system = op[missing][:, missing].tocsc()
        rhs = -(op[missing][:, observed] @ flat[observed])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sol = np.asarray(spsolve(system, rhs), dtype=np.float64).reshape(-1)

        residual = float(np.linalg.norm(system @ sol - rhs, ord=np.inf))
        bound = self.solver_tolerance * (1.0 + float(np.linalg.norm(rhs, ord=np.inf)))
        if not np.isfinite(sol).all() or residual > bound:
            raise ValueError("Graph harmonic solve is nonfinite or exceeds residual tolerance")

        out_flat = flat.copy()
        out_flat[missing] = sol
        repaired = out_flat.reshape(raw.shape) * self.scale + self.center
        repaired[obs_mask] = raw[obs_mask]
        return repaired[:, 0] if was_1d else repaired
