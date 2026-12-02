"""Run component ablation and paired scan-vs-tree index efficiency (Section 6.3).

Produces the two validation diagnostics reported in Section 6.3 (Figure 8c-d,
Table 6, and Figure 9a-b) on the 6-dataset diagnostic panel:
1. Component ablation comparing ``ortho_base``, ``ortho_top1_hard``,
   ``ortho_fixed``, and ``ortho_calibrated`` alongside retrieval/seasonal anchors
   over the first 2 frozen validation origins and missing rates 10%, 30%, 50%.
2. Paired timing and candidate-pair pruning benchmark comparing ``scan`` vs.
   ``tree`` at r=30% (1 warmup + 5 shuffled repeats) with strict zero-difference
   parity checks, one-time fit/tree-build times, and per-dataset breakdowns.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from importlib.util import find_spec
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if find_spec("orthobridge") is None:
    sys.path.insert(0, str(ROOT / "src"))

from orthobridge import OrthoBridgeIndex
from orthobridge.baselines import build_fitted_method
from orthobridge.protocol import compute_metrics, load_benchmark_series, make_masked_window


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the ablation and index efficiency study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/ablation_efficiency.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--modes",
        type=str,
        default="",
        help="Optional comma-separated override for ablation modes (default: config ablation_modes)",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/ablation_efficiency")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    modes = (
        [m.strip() for m in args.modes.split(",") if m.strip()]
        if args.modes
        else list(cfg["ablation_modes"])
    )
    origins_cap = int(cfg.get("ablation_origins_per_dataset", 2))
    series_list = [load_benchmark_series(did, args.data_dir) for did in cfg["diagnostic_datasets"]]

    # --- 1. Component Ablation (Figure 8c-d) ---
    print("=== 1. Component Ablation (Validation Diagnostic Panel, Section 6.3) ===")
    ablation_scores: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)

    for prep in series_list:
        runners = {m: build_fitted_method(m, prep, backend="auto") for m in cfg["ablation_methods"]}
        selected_origins = prep.validation_origins[:origins_cap]
        for mode in modes:
            ds_by_method: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for origin in selected_origins:
                for rate in cfg["ablation_rates"]:
                    win = make_masked_window(
                        prep, origin=origin, mode=mode, rate=rate, seed=42, split="validation"
                    )
                    if not win.hidden.any() or not win.observed.any():
                        continue
                    for method, runner in runners.items():
                        out, _ = runner.impute_fn(win.raw_masked, win.inference_seed)
                        scores = compute_metrics(out, win.truth, win.hidden, prep.score_scale)
                        ds_by_method[method].append((scores["nmae"], scores["nmse"]))

            for method, vals in ds_by_method.items():
                ablation_scores[(method, mode)].append(
                    (statistics.fmean(v[0] for v in vals), statistics.fmean(v[1] for v in vals))
                )

    ablation_summary = {}
    print(f"{'Variant':20s}  {'Block NMAE/NMSE':>18s}  {'Tail NMAE/NMSE':>18s}")
    for method in cfg["ablation_methods"]:
        entry = {}
        for mode in modes:
            vals = ablation_scores.get((method, mode), [])
            if vals:
                entry[f"{mode}_nmae"] = round(statistics.fmean(v[0] for v in vals), 6)
                entry[f"{mode}_nmse"] = round(statistics.fmean(v[1] for v in vals), 6)
        ablation_summary[method] = entry
        b_nmae = entry.get("block_nmae", float("nan"))
        b_nmse = entry.get("block_nmse", float("nan"))
        t_nmae = entry.get("tail_nmae", float("nan"))
        t_nmse = entry.get("tail_nmse", float("nan"))
        print(f"{method:20s}  {b_nmae:8.4f} / {b_nmse:7.4f}  {t_nmae:8.4f} / {t_nmse:7.4f}")

    # --- 2. Paired Scan vs. Tree Runtime & Candidate-Pair Pruning (Table 6 & Figure 9a-b) ---
    warmups = int(cfg.get("efficiency_warmups", 1))
    repeats = int(cfg["efficiency_repeats"])
    rate = float(cfg["efficiency_rate"])
    print(f"\n=== 2. Paired Scan vs. Tree Efficiency (r={rate:g}, {warmups} warmups, {repeats} repeats) ===")
    rng = np.random.default_rng(int(cfg.get("efficiency_order_seed", 20261030)))

    total_fit_seconds = 0.0
    total_tree_build_seconds = 0.0
    per_query_rows = []

    for prep in series_list:
        t_fit0 = perf_counter()
        index = OrthoBridgeIndex(prep.bank, period=prep.period)
        fit_sec = perf_counter() - t_fit0

        origin = prep.validation_origins[0]
        for mode in ("block", "tail", "point"):
            win = make_masked_window(
                prep, origin=origin, mode=mode, rate=rate, seed=42, split="validation"
            )
            samples: dict[str, list[float]] = {"scan": [], "tree": []}
            diag_by_backend: dict[str, dict] = {}
            max_diff = 0.0

            for rep in range(warmups + repeats):
                order = ["scan", "tree"]
                if rep >= warmups:
                    rng.shuffle(order)
                outputs = {}
                for backend in order:
                    t0 = perf_counter()
                    res = index.repair(win.normalized_masked, shrinkage=0.75, backend=backend)
                    elapsed = perf_counter() - t0
                    if rep >= warmups:
                        samples[backend].append(elapsed)
                    outputs[backend] = res
                    diag_by_backend[backend] = res.diagnostics
                diff = float(np.max(np.abs(outputs["scan"].values - outputs["tree"].values)))
                if (not np.isfinite(diff) or diff > 1e-10
                        or diag_by_backend["scan"]["gaps"] != diag_by_backend["tree"]["gaps"]):
                    raise ValueError(f"Scan/tree candidate or output mismatch on {prep.dataset_id}, {mode}, {origin}")
                max_diff = max(max_diff, diff)

            per_query_rows.append({
                "dataset_id": prep.dataset_id,
                "paper_name": prep.paper_name,
                "mode": mode,
                "rate": rate,
                "origin": int(origin),
                "donor_count": len(prep.bank),
                "scan_median_seconds": statistics.median(samples["scan"]),
                "tree_median_seconds": statistics.median(samples["tree"]),
                "scan_pair_evaluations": int(diag_by_backend["scan"]["pair_evaluations"]),
                "tree_pair_evaluations": int(diag_by_backend["tree"]["pair_evaluations"]),
                "max_abs_diff": max_diff,
            })

        # Include any lazily built reversed index if triggered by a leading gap.
        tree_sec = float(index.build_diagnostics["tree_build_seconds"])
        if index._reverse is not None:
            fit_sec += float(index._reverse.build_diagnostics["reference_preparation_seconds"])
            tree_sec += float(index._reverse.build_diagnostics["tree_build_seconds"])
        total_fit_seconds += fit_sec
        total_tree_build_seconds += tree_sec

    print(
        f"One-time {len(series_list)}-dataset preparation: fit={total_fit_seconds:.3f}s, "
        f"tree_build={total_tree_build_seconds:.3f}s"
    )
    timing_summary = {
        "fit_seconds_6datasets": round(total_fit_seconds, 6),
        "tree_build_seconds_6datasets": round(total_tree_build_seconds, 6),
        "by_mode": {},
    }
    for mode in ("block", "tail", "point"):
        sub = [r for r in per_query_rows if r["mode"] == mode]
        scan_sum = sum(r["scan_median_seconds"] for r in sub)
        tree_sum = sum(r["tree_median_seconds"] for r in sub)
        eval_scan = sum(r["scan_pair_evaluations"] for r in sub)
        eval_tree = sum(r["tree_pair_evaluations"] for r in sub)
        max_diff = max(r["max_abs_diff"] for r in sub)
        pruning = (
            (1.0 - eval_tree / eval_scan) * 100.0
            if (mode != "tail" and eval_scan > 0)
            else None
        )
        timing_summary["by_mode"][mode] = {
            "queries": len(sub),
            "scan_seconds": round(scan_sum, 6),
            "tree_seconds": round(tree_sum, 6),
            "pair_pruning_pct": round(pruning, 4) if pruning is not None else None,
            "max_abs_diff": max_diff,
        }
        pruning_str = f"{pruning:6.2f}%" if pruning is not None else "   --- "
        print(
            f"mode={mode:5s}  scan={scan_sum:.3f}s  tree={tree_sum:.3f}s  "
            f"pair_pruning={pruning_str}  max_diff={max_diff:.1f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "timing_by_dataset.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_query_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_query_rows)

    out_file = args.output_dir / "ablation_efficiency_summary.json"
    out_file.write_text(
        json.dumps(
            {
                "ablation": ablation_summary,
                "efficiency": timing_summary,
                "per_dataset_timing": per_query_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved ablation & efficiency results to {out_file} and {csv_path}")


if __name__ == "__main__":
    main()
