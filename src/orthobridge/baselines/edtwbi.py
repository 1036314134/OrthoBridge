"""Two-sided eDTWBI retrieval used in the ERCOT motivation example."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _best_match(context, candidates):
    """Minimize unnormalized L1 DTW over (donor, offset), breaking ties in that order."""
    length = len(context)
    shape = candidates.shape[:2]
    previous = np.full((length + 1, *shape), np.inf)
    current = np.empty_like(previous)
    previous[0] = 0.0
    for value in context:
        current[0] = np.inf
        for col in range(length):
            predecessor = np.minimum(previous[col], previous[col + 1])
            current[col + 1] = np.abs(value - candidates[:, :, col]) + np.minimum(
                predecessor, current[col]
            )
        previous, current = current, previous
    row, offset = np.unravel_index(np.argmin(previous[-1]), shape)
    return int(row), int(offset), float(previous[-1, row, offset])


def two_sided_dtw(query, donors, start, stop):
    """Average forward/backward continuations of the best matching gap-length flanks.

    Each side searches all eligible offsets in the historical windows independently.
    A boundary gap without two finite flanks has no prediction under this protocol.
    """
    query = np.asarray(query, dtype=np.float64)
    donors = np.asarray(donors, dtype=np.float64)
    length = stop - start
    if (query.ndim != 1 or length <= 0 or start < length or stop + length > len(query)
            or donors.ndim != 2 or not len(donors) or donors.shape[1] < 2 * length):
        raise ValueError("Expected two full query flanks and donors long enough for a continuation")
    left, right = query[start-length:start], query[stop:stop+length]
    if not (np.isfinite(left).all() and np.isfinite(right).all() and np.isfinite(donors).all()):
        raise ValueError("DTW requires finite flanks and complete donors")
    windows = sliding_window_view(donors, length, axis=1)
    li, ls, lc = _best_match(left, windows[:, :-length])
    ri, local_offset, rc = _best_match(right, windows[:, length:])
    rs = length + local_offset
    prediction = (donors[li, ls+length:ls+2*length] + donors[ri, rs-length:rs]) / 2
    repaired = query.copy()
    repaired[start:stop] = prediction
    return repaired, {"before": {"donor_row": li, "start": ls, "dtw_cost": lc},
                      "after": {"donor_row": ri, "start": rs, "dtw_cost": rc}}
