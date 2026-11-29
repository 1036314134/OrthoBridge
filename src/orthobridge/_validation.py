"""Input validation helpers shared by OrthoBridge and JointBridge.

These checks enforce numeric types, finiteness, and array shapes upfront so
downstream numerical kernels can rely on clean float64 inputs.
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np


def _integer(value: int, name: str) -> int:
    """Validate that ``value`` is a positive integer (>= 1), rejecting booleans."""
    # In Python, bool is a subclass of Integral, so we reject it explicitly.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _scalar(value: float, name: str, *, positive: bool) -> float:
    """Validate that ``value`` is a finite real scalar (strictly positive or nonnegative)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not np.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def _query(values: np.ndarray, length: int) -> np.ndarray:
    """Validate and copy a 1D query series into a writable float64 array.

    Missing timestamps must be represented by ``NaN``; infinities and all-missing
    queries are rejected.
    """
    result = np.asarray(values)
    if result.ndim != 1 or result.size != length or result.dtype.kind not in "iuf":
        raise ValueError(f"query must be a real one-dimensional array of length {length}")
    result = result.astype(np.float64, copy=True)
    if np.isinf(result).any():
        raise ValueError("query must not contain infinity; use NaN for missing values")
    if np.isnan(result).all():
        raise ValueError("query must contain at least one observed value")
    return result


def _references(values: np.ndarray) -> np.ndarray:
    """Validate a 2D reference bank matrix of complete, finite float64 windows."""
    result = np.asarray(values)
    if result.ndim != 2 or min(result.shape) == 0 or result.dtype.kind not in "iuf":
        raise ValueError("references must be a nonempty real matrix")
    result = result.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("references must be complete and finite")
    return result
