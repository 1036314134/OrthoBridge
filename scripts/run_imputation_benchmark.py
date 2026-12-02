"""Run the 20-dataset missing-value imputation benchmark (Sections 6.2 & 6.3).

Evaluates ``OrthoBridge`` and selected baselines under the paper's chronological
70/10/20 protocol, aggregating NMAE and NMSE hierarchically across origins,
seeds, missing rates, datasets, and mask modes. Also records missing-rate curves
(Figure 7), domain breakdowns (Figure 8a), paired ``JointBridge`` comparisons on
identical two-anchor ``block`` intervals (Table 5 & Figure 8b), and 20-dataset
``auto`` routing efficiency and pair pruning statistics (Table 6).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from importlib.util import find_spec
from itertools import product
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if find_spec("orthobridge") is None:
    sys.path.insert(0, str(ROOT / "src"))

from orthobridge.baselines import ALL_SUPPORTED_METHODS, PAPER_14_METHODS, build_fitted_method
from orthobridge.protocol import (
    DEFAULT_CALIBRATION_SHRINKAGES,
    calibrate_shrinkage,
    compute_metrics,
    evaluation_axes,
    load_benchmark_series,
    make_masked_window,
)

NON_NEURAL_8 = (
    "ortho_calibrated",
    "linear",
    "seasonal",
    "hankel_softimpute",
    "graph_laplacian",
    "observed_knn",
    "kdtree_knn",
    "seasonal_knn",
)

DOMAIN_GROUPS = {
    "Power Grid": ("Power Grid",),
    "Renewables": ("Wind Energy", "Solar Energy"),
    "Weather & Air": ("Meteorology", "Air Quality"),
    "Traffic & Bldg": ("Traffic", "Mobility", "Smart Building"),
    "Oceanography": ("Oceanography",),
    "Finance & Macro": ("Finance", "Macroeconomics"),
    "Industrial & IT": ("Cloud IT", "Industrial"),
}


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the imputation benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Directory containing datasets_metadata.json and orthobridge_datasets_uv512.npz",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="principal20",
        help="Comma-separated dataset IDs/names, or 'principal20'",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="all14",
        help="Comma-separated methods or presets ('all14', 'non_neural', 'joint_bridge', ...)",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="block,tail",
        help="Comma-separated mask modes (block,tail,point)",
    )
    parser.add_argument(
        "--rates",
        type=str,
        default="0.1,0.2,0.3,0.4,0.5",
        help="Comma-separated missing rates",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44,45,46",
        help="Comma-separated test evaluation seeds",
    )
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--max-origins", type=int, help="First N origins per dataset and split (smoke run)")
    parser.add_argument("--auto-efficiency", action="store_true",
                        help="Run only Table 6 auto routing, including validation and zero-rate test controls")
    parser.add_argument("--backend", choices=("auto", "tree", "scan"), default="auto")
    parser.add_argument(
        "--paired-joint-bridge",
        action="store_true",
        help="Also evaluate paired OrthoBridge vs. JointBridge on both test and validation splits",
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Re-run training-prefix shrinkage calibration instead of using frozen defaults",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device for neural baselines (e.g., cpu or cuda:0)",
    )
    parser.add_argument(
        "--neural-epochs",
        type=int,
        default=50,
        help="Training epochs for neural baselines",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/imputation_benchmark")
    return parser.parse_args()


def resolve_datasets(spec: str, data_dir: Path) -> list[str]:
    """Expand ``principal20`` or parse a comma-separated list of dataset identifiers."""
    catalog = json.loads((data_dir / "datasets_metadata.json").read_text(encoding="utf-8"))
    if spec == "principal20":
        return [d["dataset_id"] for d in catalog["datasets"] if d["in_principal_20"]]
    return [item.strip() for item in spec.split(",") if item.strip()]


def resolve_methods(spec: str) -> list[str]:
    """Expand preset groups (``all14``, ``non_neural``) and deduplicate method names."""
    expanded: list[str] = []
    for token in (m.strip() for m in spec.split(",") if m.strip()):
        if token == "all14":
            expanded.extend(PAPER_14_METHODS)
        elif token == "non_neural":
            expanded.extend(NON_NEURAL_8)
        elif token in ALL_SUPPORTED_METHODS:
            expanded.append(token)
        else:
            raise ValueError(
                f"Unsupported method {token!r}; valid options: {ALL_SUPPORTED_METHODS}"
            )
    seen = set()
    return [m for m in expanded if not (m in seen or seen.add(m))]


def aggregate_hierarchy(
    buckets: dict[tuple[str, str, str, float, int], list[tuple[float, float]]],
    method: str,
    datasets: list[str],
    modes: list[str],
    rates: list[float],
    seeds: list[int],
) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
    """Equal-weight aggregation: origins -> seeds -> rates -> datasets -> modes."""
    mode_metrics: dict[str, tuple[float, float]] = {}
    dataset_overall: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for mode in modes:
        ds_nmae, ds_nmse = [], []
        for did in datasets:
            rate_nmae, rate_nmse = [], []
            for rate in rates:
                seed_nmae, seed_nmse = [], []
                for seed in seeds:
                    vals = buckets.get((method, did, mode, rate, seed), [])
                    if vals:
                        seed_nmae.append(statistics.fmean(v[0] for v in vals))
                        seed_nmse.append(statistics.fmean(v[1] for v in vals))
                if seed_nmae:
                    rate_nmae.append(statistics.fmean(seed_nmae))
                    rate_nmse.append(statistics.fmean(seed_nmse))
            if rate_nmae:
                m_nmae, m_nmse = statistics.fmean(rate_nmae), statistics.fmean(rate_nmse)
                ds_nmae.append(m_nmae)
                ds_nmse.append(m_nmse)
                dataset_overall[did].append((m_nmae, m_nmse))
        if ds_nmae:
            mode_metrics[mode] = (statistics.fmean(ds_nmae), statistics.fmean(ds_nmse))

    per_ds = {
        did: (
            statistics.fmean(v[0] for v in vals),
            statistics.fmean(v[1] for v in vals),
        )
        for did, vals in dataset_overall.items()
        if vals
    }
    return mode_metrics, per_ds


def run_paired_jb_split(
    prepared_list: list,
    rates: list[float],
    seeds: list[int],
    split: str,
    backend: str,
    shrinkage_map: dict[str, float],
    max_origins: int | None,
) -> dict:
    """Evaluate OrthoBridge and JointBridge strictly on shared two-anchor block intervals."""
    paired_buckets: dict[tuple[str, str, str, float, int], list[tuple[float, float]]] = defaultdict(list)
    eff_seeds = seeds if split == "test" else [42]

    for prep in prepared_list:
        origins = (prep.test_origins if split == "test" else prep.validation_origins)[:max_origins]
        if not origins or len(prep.bank) == 0:
            continue
        ortho = build_fitted_method(
            "ortho_calibrated", prep, backend=backend, shrinkage_map=shrinkage_map
        )
        jb = build_fitted_method("joint_bridge", prep, backend=backend)

        for seed in eff_seeds:
            for rate in rates:
                for origin in origins:
                    win = make_masked_window(
                        prep, origin=origin, mode="block", rate=rate, seed=seed, split=split
                    )
                    if (
                        not win.hidden.any()
                        or not win.observed.any()
                        or np.isnan(win.raw_masked[0])
                        or np.isnan(win.raw_masked[-1])
                    ):
                        continue
                    out_o, _ = ortho.impute_fn(win.raw_masked, win.inference_seed)
                    out_j, _ = jb.impute_fn(win.raw_masked, win.inference_seed)
                    sc_o = compute_metrics(out_o, win.truth, win.hidden, prep.score_scale)
                    sc_j = compute_metrics(out_j, win.truth, win.hidden, prep.score_scale)
                    paired_buckets[("ortho_calibrated", prep.dataset_id, "block", rate, seed)].append(
                        (sc_o["nmae"], sc_o["nmse"])
                    )
                    paired_buckets[("joint_bridge", prep.dataset_id, "block", rate, seed)].append(
                        (sc_j["nmae"], sc_j["nmse"])
                    )
    return summarize_pairs(paired_buckets, [p.dataset_id for p in prepared_list], rates, eff_seeds)


def summarize_pairs(paired_buckets, dids, rates, eff_seeds) -> dict:
    if not paired_buckets:
        return {"queries": 0}
    ortho_modes, _ = aggregate_hierarchy(
        paired_buckets, "ortho_calibrated", dids, ["block"], rates, eff_seeds
    )
    jb_modes, _ = aggregate_hierarchy(
        paired_buckets, "joint_bridge", dids, ["block"], rates, eff_seeds
    )
    o_nmae, o_nmse = ortho_modes["block"]
    j_nmae, j_nmse = jb_modes["block"]
    verdicts = {metric: Counter() for metric in ("nmae", "nmse")}
    for key, ortho_scores in paired_buckets.items():
        method, *condition = key
        if method != "ortho_calibrated":
            continue
        for ortho, joint in zip(ortho_scores, paired_buckets[("joint_bridge", *condition)], strict=True):
            for metric, a, b in zip(verdicts, ortho, joint):
                verdicts[metric]["wins" if a < b else "losses" if a > b else "ties"] += 1
    total_q = sum(verdicts["nmae"].values())
    return {
        "queries": total_q,
        "nmae": {
            "joint_bridge": round(j_nmae, 6),
            "ortho_calibrated": round(o_nmae, 6),
            "reduction_pct": round(100.0 * (1.0 - o_nmae / j_nmae), 4) if j_nmae else None,
            "wins": verdicts["nmae"]["wins"],
            "ties": verdicts["nmae"]["ties"],
            "losses": verdicts["nmae"]["losses"],
        },
        "nmse": {
            "joint_bridge": round(j_nmse, 6),
            "ortho_calibrated": round(o_nmse, 6),
            "reduction_pct": round(100.0 * (1.0 - o_nmse / j_nmse), 4) if j_nmse else None,
            "wins": verdicts["nmse"]["wins"],
            "ties": verdicts["nmse"]["ties"],
            "losses": verdicts["nmse"]["losses"],
        },
    }


def main() -> None:
    args = parse_args()
    dataset_keys = resolve_datasets(args.datasets, args.data_dir)
    methods = resolve_methods(args.methods)
    modes, rates, test_seeds = evaluation_axes(args.modes, args.rates, args.seeds, args.max_origins)
    seeds = test_seeds if args.split == "test" else [42]
    if not dataset_keys or not methods:
        raise ValueError("Select at least one dataset and one method")
    prepared_list = [load_benchmark_series(k, args.data_dir) for k in dataset_keys]
    if len({p.dataset_id for p in prepared_list}) != len(prepared_list):
        raise ValueError("Each dataset may be selected only once")
    shrinkage_map = (
        calibrate_shrinkage(prepared_list)
        if args.recalibrate
        else dict(DEFAULT_CALIBRATION_SHRINKAGES)
    )

    if args.auto_efficiency:
        from auto_routing import run_auto_routing

        efficiency = run_auto_routing(prepared_list, modes, rates, test_seeds, args.max_origins, shrinkage_map)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / "auto_efficiency.json"
        path.write_text(json.dumps(efficiency, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Saved auto routing and scan parity measurements to {path}")
        return

    origin_buckets: dict[tuple[str, str, str, float, int], list[tuple[float, float]]] = defaultdict(list)
    paired_jb_buckets: dict[tuple[str, str, str, float, int], list[tuple[float, float]]] = defaultdict(list)
    both_jb_and_ortho = "ortho_calibrated" in methods and "joint_bridge" in methods

    ortho_eff = {
        "fit_seconds": 0.0,
        "tree_build_seconds": 0.0,
        "query_seconds_by_mode": defaultdict(float),
        "queries_by_mode": Counter(),
        "pair_evaluations": 0,
        "pair_possible": 0,
    }

    for prep in prepared_list:
        origins = (prep.test_origins if args.split == "test" else prep.validation_origins)[:args.max_origins]
        if not origins or len(prep.bank) == 0:
            raise ValueError(f"No benchmark origins or complete training donors for {prep.dataset_id}")

        print(
            f"[{prep.paper_name:13s}] T={len(prep.series):8d}, P={prep.period:5d}, "
            f"donors={len(prep.bank):3d}, origins={len(origins)}"
        )

        seen_ortho_build = False
        for method in methods:
            runner = build_fitted_method(
                method, prep, backend=args.backend, shrinkage_map=shrinkage_map,
                device=args.device, neural_epochs=args.neural_epochs,
            )
            for seed, mode, rate, origin in product(seeds, modes, rates, origins):
                win = make_masked_window(
                    prep, origin=origin, mode=mode, rate=rate, seed=seed, split=args.split
                )
                if not win.hidden.any() or not win.observed.any():
                    continue

                interior_only = not (
                    np.isnan(win.raw_masked[0]) or np.isnan(win.raw_masked[-1])
                )
                if method == "joint_bridge" and (not interior_only or mode != "block"):
                    continue
                imputed, diag = runner.impute_fn(win.raw_masked, win.inference_seed)
                scores = compute_metrics(
                    imputed, win.truth, win.hidden, prep.score_scale
                )
                if (both_jb_and_ortho and mode == "block" and interior_only
                        and method in ("ortho_calibrated", "joint_bridge")):
                    paired_jb_buckets[(method, prep.dataset_id, mode, rate, seed)].append(
                        (scores["nmae"], scores["nmse"])
                    )
                origin_buckets[(method, prep.dataset_id, mode, rate, seed)].append(
                    (scores["nmae"], scores["nmse"])
                )

                if method == "ortho_calibrated" and diag:
                    if not seen_ortho_build and "forward" in diag["index_build"]:
                        fwd = diag["index_build"]["forward"]
                        ortho_eff["fit_seconds"] += float(
                            fwd.get("reference_preparation_seconds", 0.0)
                        )
                        ortho_eff["tree_build_seconds"] += float(
                            fwd.get("tree_build_seconds", 0.0)
                        )
                        seen_ortho_build = True
                    ortho_eff["query_seconds_by_mode"][mode] += float(
                        diag.get("query_seconds", 0.0)
                    )
                    ortho_eff["queries_by_mode"][mode] += 1
                    if mode == "block":
                        int_gaps = sum(
                            1 for g in diag.get("gaps", []) if g.get("kind") == "internal"
                        )
                        if int_gaps > 0:
                            n_prime = int(diag.get("reference_count", len(prep.bank))) + 1
                            ortho_eff["pair_evaluations"] += int(
                                diag.get("pair_evaluations", 0)
                            )
                            ortho_eff["pair_possible"] += int_gaps * (n_prime ** 2)

            del runner

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dids = [p.dataset_id for p in prepared_list]
    summary_rows = []
    per_dataset_rows = []

    print("\n=== Aggregate Benchmark Summary (Section 6.2, Table 3) ===")
    print(
        f"{'Method':20s}  {'Overall NMAE':>12s}  {'Overall NMSE':>12s}  "
        f"{'Block NMAE':>10s}  {'Tail NMAE':>10s}"
    )

    per_ds_by_method: dict[str, dict[str, tuple[float, float]]] = {}
    for method in methods:
        mode_metrics, per_ds = aggregate_hierarchy(
            origin_buckets, method, dids, modes, rates, seeds
        )
        per_ds_by_method[method] = per_ds
        overall_nmae = (
            statistics.fmean(v[0] for v in per_ds.values()) if per_ds else float("nan")
        )
        overall_nmse = (
            statistics.fmean(v[1] for v in per_ds.values()) if per_ds else float("nan")
        )
        b_nmae, b_nmse = mode_metrics.get("block", (float("nan"), float("nan")))
        t_nmae, t_nmse = mode_metrics.get("tail", (float("nan"), float("nan")))
        row = {
            "method": method,
            "overall_nmae": round(overall_nmae, 6),
            "overall_nmse": round(overall_nmse, 6),
            "block_nmae": round(b_nmae, 6),
            "block_nmse": round(b_nmse, 6),
            "tail_nmae": round(t_nmae, 6),
            "tail_nmse": round(t_nmse, 6),
        }
        summary_rows.append(row)
        print(
            f"{method:20s}  {row['overall_nmae']:12.4f}  {row['overall_nmse']:12.4f}  "
            f"{row['block_nmae']:10.4f}  {row['tail_nmae']:10.4f}"
        )
        for prep in prepared_list:
            if prep.dataset_id in per_ds:
                dn, dm = per_ds[prep.dataset_id]
                per_dataset_rows.append({
                    "method": method,
                    "dataset_id": prep.dataset_id,
                    "paper_name": prep.paper_name,
                    "domain": prep.domain,
                    "nmae": round(dn, 6),
                    "nmse": round(dm, 6),
                })

    # Rank only methods evaluated on the same full support. JointBridge is a paired control.
    full_means = {name: statistics.fmean(pair[0] for pair in values.values())
                  for name, values in per_ds_by_method.items() if name != "joint_bridge" and values}
    for row in summary_rows:
        mean = full_means.get(row["method"])
        row["rank"] = None if mean is None else 1 + sum(other < mean for other in full_means.values())
    summary_rows.sort(key=lambda row: row["rank"] if row["rank"] is not None else len(methods) + 1)

    # Missing-rate curves (Figure 7)
    rate_curve_rows = []
    for mode in modes:
        for rate in rates:
            for method in methods:
                m_metrics, _ = aggregate_hierarchy(
                    origin_buckets, method, dids, [mode], [rate], seeds
                )
                if mode in m_metrics:
                    rn, rm = m_metrics[mode]
                    rate_curve_rows.append({
                        "mode": mode,
                        "rate": rate,
                        "method": method,
                        "nmae": round(rn, 6),
                        "nmse": round(rm, 6),
                    })

    # Domain breakdown (Figure 8a)
    domain_nmae: dict[str, dict[str, float]] = {}
    for group_label, raw_domains in DOMAIN_GROUPS.items():
        group_ids = [p.dataset_id for p in prepared_list if p.domain in raw_domains]
        if not group_ids:
            continue
        domain_nmae[group_label] = {}
        for method in methods:
            vals = [per_ds_by_method[method][did][0] for did in group_ids if did in per_ds_by_method[method]]
            if vals:
                domain_nmae[group_label][method] = round(statistics.fmean(vals), 6)

    # Paired JointBridge summary (Section 6.3, Table 5 & Figure 8b)
    paired_jb_summary = {}
    if both_jb_and_ortho and "block" in modes:
        paired_jb_summary[args.split] = summarize_pairs(
            paired_jb_buckets, dids, rates, seeds
        )
    if args.paired_joint_bridge:
        for sp in ("test", "validation"):
            if sp not in paired_jb_summary:
                paired_jb_summary[sp] = run_paired_jb_split(
                    prepared_list, rates, test_seeds, sp, args.backend, shrinkage_map, args.max_origins
                )

    # OrthoBridge 20-dataset auto-routing efficiency summary
    pruning_pct = (
        round(100.0 * (1.0 - ortho_eff["pair_evaluations"] / ortho_eff["pair_possible"]), 4)
        if ortho_eff["pair_possible"] > 0
        else None
    )
    efficiency_payload = {
        "split": args.split, "workload": "positive-rate quality requests",
        "backend": args.backend,
        "fit_seconds": round(ortho_eff["fit_seconds"], 4),
        "tree_build_seconds": round(ortho_eff["tree_build_seconds"], 4),
        "query_seconds_by_mode": {
            k: round(v, 4) for k, v in ortho_eff["query_seconds_by_mode"].items()
        },
        "queries_by_mode": dict(ortho_eff["queries_by_mode"]),
        "pair_pruning_pct": pruning_pct,
    }
    if pruning_pct is not None:
        print(f"\n[OrthoBridge Efficiency] two-anchor pair pruning = {pruning_pct:.2f}%")

    for row in summary_rows:
        for key, value in row.items():
            if isinstance(value, float) and not np.isfinite(value):
                row[key] = None
    csv_path = args.output_dir / "summary_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    if per_dataset_rows:
        with (args.output_dir / "per_dataset_metrics.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(per_dataset_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_dataset_rows)

    if rate_curve_rows:
        with (args.output_dir / "rate_curves.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rate_curve_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rate_curve_rows)

    payload = {
        "split": args.split, "datasets": dids, "modes": modes, "rates": rates, "seeds": seeds,
        "max_origins": args.max_origins,
        "shrinkage_map": shrinkage_map,
        "results": summary_rows,
        "domain_nmae": domain_nmae,
        "orthobridge_efficiency": efficiency_payload,
    }
    if paired_jb_summary:
        payload["joint_bridge_paired"] = paired_jb_summary

    (args.output_dir / "summary_metrics.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved summary table and detailed metrics to {args.output_dir}")


if __name__ == "__main__":
    main()
