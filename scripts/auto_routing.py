"""Measure the paper's 20-dataset auto-routing workload and audit scan parity."""

from collections import Counter
from itertools import product

import numpy as np

from orthobridge import OrthoBridgeIndex
from orthobridge.protocol import make_masked_window, select_shrinkage


def run_auto_routing(prepared, modes, rates, test_seeds, max_origins, shrinkages):
    if set(modes) - {"block", "tail"}:
        raise ValueError("The auto-routing workload covers block and tail masks")
    totals = Counter()
    queries = Counter()
    seconds = Counter()
    max_diff = 0.0
    for series in prepared:
        index = OrthoBridgeIndex(series.bank, period=series.period)
        parity = Counter()
        for split in ("validation", "test"):
            origins = series.test_origins if split == "test" else series.validation_origins
            seeds = test_seeds if split == "test" else [42]
            split_rates = [0.0, *rates] if split == "test" else rates
            requests = product(seeds, origins[:max_origins], modes, split_rates)
            for seed, origin, mode, rate in requests:
                win = make_masked_window(series, origin, mode, rate, seed, split)
                if not win.observed.any():
                    continue
                shrinkage = select_shrinkage(win.raw_masked, shrinkages)
                result = index.repair(win.normalized_masked, backend="auto", shrinkage=shrinkage)
                diag = result.diagnostics
                queries[mode] += 1
                seconds[mode] += diag["query_seconds"]
                totals["zero_rate_queries"] += int(rate == 0.0)
                if mode == "block" and rate > 0:
                    gaps = sum(g["kind"] == "internal" for g in diag["gaps"])
                    if gaps:
                        totals["pair_evaluated"] += diag["pair_evaluations"]
                        totals["pair_possible"] += gaps * (diag["reference_count"] + 1) ** 2
                if rate > 0 and parity[mode] < 2:
                    scan = index.repair(win.normalized_masked, backend="scan", shrinkage=shrinkage)
                    diff = float(np.max(np.abs(result.values - scan.values)))
                    if not np.isfinite(diff) or diff > 1e-10 or diag["gaps"] != scan.diagnostics["gaps"]:
                        raise ValueError(f"Scan parity failed on {series.dataset_id} {split} {origin} {mode} {rate}")
                    max_diff = max(max_diff, diff)
                    parity[mode] += 1
        totals["parity_checked"] += sum(parity.values())
    possible = totals["pair_possible"]
    return {
        "datasets": [series.dataset_id for series in prepared],
        "modes": modes, "rates": rates, "test_seeds": test_seeds, "max_origins": max_origins,
        "queries_by_mode": dict(queries), "query_seconds_by_mode": dict(seconds),
        "total_queries": sum(queries.values()), "zero_rate_queries": totals["zero_rate_queries"],
        "pair_evaluated": totals["pair_evaluated"], "pair_possible": possible,
        "pair_pruning_pct": 100.0 * (1.0 - totals["pair_evaluated"] / possible) if possible else None,
        "parity_checked": totals["parity_checked"], "max_abs_diff": max_diff,
    }
