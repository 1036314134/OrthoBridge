"""Run component ablation and paired scan-vs-tree index efficiency (Section 6.4).

Produces two validation diagnostics on the 6-dataset diagnostic panel:
1. Component ablation comparing ``ortho_base``, ``ortho_top1_hard``,
   ``ortho_fixed``, and ``ortho_calibrated`` alongside retrieval/seasonal anchors.
2. Paired timing and candidate-pair pruning benchmark comparing ``scan`` vs.
   ``tree`` over repeated runs with a strict zero-difference parity check.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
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
        default="block,tail",
        help="Comma-separated ablation modes (e.g., block,tail or block,tail,point)",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/ablation_efficiency")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    series_list = [load_benchmark_series(did, args.data_dir) for did in cfg["diagnostic_datasets"]]

    # --- 1. Component Ablation ---
    print("=== 1. Component Ablation (Validation Diagnostic Panel) ===")
    ablation_scores: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)

    for prep in series_list:
        runners = {m: build_fitted_method(m, prep, backend="auto") for m in cfg["ablation_methods"]}
        for mode in modes:
            ds_by_method: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for rate in cfg["ablation_rates"]:
                for origin in prep.validation_origins:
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
        b_vals = ablation_scores[(method, "block")]
        t_vals = ablation_scores[(method, "tail")]
        b_nmae = statistics.fmean(v[0] for v in b_vals)
        b_nmse = statistics.fmean(v[1] for v in b_vals)
        t_nmae = statistics.fmean(v[0] for v in t_vals)
        t_nmse = statistics.fmean(v[1] for v in t_vals)
        entry = {
            "block_nmae": round(b_nmae, 6),
            "block_nmse": round(b_nmse, 6),
            "tail_nmae": round(t_nmae, 6),
            "tail_nmse": round(t_nmse, 6),
        }
        if (method, "point") in ablation_scores and ablation_scores[(method, "point")]:
            entry["point_nmae"] = round(
                statistics.fmean(v[0] for v in ablation_scores[(method, "point")]), 6
            )
        ablation_summary[method] = entry
        print(f"{method:20s}  {b_nmae:8.4f} / {b_nmse:7.4f}  {t_nmae:8.4f} / {t_nmse:7.4f}")

    # --- 2. Paired Scan vs. Tree Runtime & Candidate-Pair Pruning ---
    print("\n=== 2. Paired Scan vs. Tree Efficiency (r=0.3, exact parity check) ===")
    repeats = int(cfg["efficiency_repeats"])
    rate = float(cfg["efficiency_rate"])
    timing_summary = {}

    for mode in ("block", "tail", "point"):
        scan_totals, tree_totals = [], []
        eval_scan, eval_tree = 0, 0
        max_diff = 0.0

        # Pre-build every index tree outside the timed query loop so we measure pure query cost.
        prebuilt = []
        for prep in series_list:
            index = OrthoBridgeIndex(prep.bank, period=prep.period)
            index._ensure_tree()
            origin = prep.validation_origins[0]
            win = make_masked_window(
                prep, origin=origin, mode=mode, rate=rate, seed=42, split="validation"
            )
            prebuilt.append((index, win))

        for rep_id in range(repeats):
            t0 = perf_counter()
            scan_outs = [idx.repair(win.normalized_masked, backend="scan") for idx, win in prebuilt]
            scan_totals.append(perf_counter() - t0)

            t1 = perf_counter()
            tree_outs = [idx.repair(win.normalized_masked, backend="tree") for idx, win in prebuilt]
            tree_totals.append(perf_counter() - t1)

            if rep_id == 0:
                for sr, tr in zip(scan_outs, tree_outs):
                    max_diff = max(max_diff, float(np.max(np.abs(sr.values - tr.values))))
                    eval_scan += sr.diagnostics["pair_evaluations"]
                    eval_tree += tr.diagnostics["pair_evaluations"]

        pruning = (1.0 - eval_tree / eval_scan) * 100.0 if eval_scan > 0 else 0.0
        timing_summary[mode] = {
            "scan_median_s": round(statistics.median(scan_totals), 6),
            "tree_median_s": round(statistics.median(tree_totals), 6),
            "pair_pruning_pct": round(pruning, 4) if eval_scan > 0 else None,
            "max_abs_diff": max_diff,
        }
        print(
            f"mode={mode:5s}  scan={timing_summary[mode]['scan_median_s']:.4f}s  "
            f"tree={timing_summary[mode]['tree_median_s']:.4f}s  "
            f"pair_pruning={pruning:6.2f}%  max_diff={max_diff:.1f}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "ablation_efficiency_summary.json"
    out_file.write_text(
        json.dumps({"ablation": ablation_summary, "efficiency": timing_summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved ablation & efficiency results to {out_file}")


if __name__ == "__main__":
    main()
