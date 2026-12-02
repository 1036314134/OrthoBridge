"""Run the 10-dataset multivariate outage comparison (Section 6.2, Table 4).

Compares univariate ``OrthoBridge`` (``UV``) against the 6 multichannel baselines
(``graph_laplacian``, ``brits``, ``csdi``, ``saits``, ``imputeformer``, ``helix``)
across the 10 multichannel datasets under synchronized station-wide outages
(``MV-sync``) and target-only masking with intact covariates (``MV-target``).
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if find_spec("orthobridge") is None:
    sys.path.insert(0, str(ROOT / "src"))

from orthobridge.baselines import (
    MV_SUPPORTED_METHODS,
    build_fitted_method,
    build_fitted_multivariate_method,
)
from orthobridge.protocol import (
    DEFAULT_CALIBRATION_SHRINKAGES,
    compute_metrics,
    evaluation_axes,
    load_multivariate_series,
    make_multivariate_masked_window,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the 10-dataset multivariate comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/multivariate_10datasets.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--datasets",
        type=str,
        default="mv10",
        help="Comma-separated dataset IDs/names, or 'mv10' for all 10 multichannel datasets",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="all6",
        help="Multivariate baselines: 'all6', 'graph_laplacian', or comma-separated subset",
    )
    parser.add_argument(
        "--views",
        type=str,
        default="UV,MV-sync,MV-target",
        help="Comma-separated settings from UV, MV-sync, MV-target",
    )
    parser.add_argument("--modes", type=str, default="block,tail")
    parser.add_argument("--rates", type=str, default="0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--max-origins", type=int, help="First N origins per dataset (smoke run)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--neural-epochs", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/multivariate_benchmark")
    return parser.parse_args()


def resolve_datasets(spec: str, cfg: dict) -> list[str]:
    """Expand ``mv10`` or parse explicit dataset identifiers."""
    if spec == "mv10":
        return list(cfg["datasets"])
    return [d.strip() for d in spec.split(",") if d.strip()]


def resolve_mv_methods(spec: str) -> list[str]:
    """Expand ``all6`` or validate explicit multivariate method names."""
    if spec == "all6":
        return list(MV_SUPPORTED_METHODS)
    chosen = [m.strip() for m in spec.split(",") if m.strip()]
    for m in chosen:
        if m not in MV_SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported multivariate baseline {m!r}; choose from {MV_SUPPORTED_METHODS}"
            )
    return chosen


def aggregate_setting(
    buckets: dict[tuple[str, str, str, str, float, int], list[tuple[float, float]]],
    view: str,
    method: str,
    datasets: list[str],
    modes: list[str],
    rates: list[float],
    seeds: list[int],
) -> dict[str, float]:
    """Equal-weight macro-average: origins -> seeds -> rates -> datasets -> modes."""
    mode_nmae, mode_nmse = {}, {}
    for mode in modes:
        ds_nmae, ds_nmse = [], []
        for did in datasets:
            rate_nmae, rate_nmse = [], []
            for rate in rates:
                seed_nmae, seed_nmse = [], []
                for seed in seeds:
                    vals = buckets.get((view, method, did, mode, rate, seed), [])
                    if vals:
                        seed_nmae.append(statistics.fmean(v[0] for v in vals))
                        seed_nmse.append(statistics.fmean(v[1] for v in vals))
                if seed_nmae:
                    rate_nmae.append(statistics.fmean(seed_nmae))
                    rate_nmse.append(statistics.fmean(seed_nmse))
            if rate_nmae:
                ds_nmae.append(statistics.fmean(rate_nmae))
                ds_nmse.append(statistics.fmean(rate_nmse))
        if ds_nmae:
            mode_nmae[mode] = statistics.fmean(ds_nmae)
            mode_nmse[mode] = statistics.fmean(ds_nmse)

    return {
        "overall_nmae": round(statistics.fmean(mode_nmae.values()), 6) if mode_nmae else float("nan"),
        "overall_nmse": round(statistics.fmean(mode_nmse.values()), 6) if mode_nmse else float("nan"),
        "block_nmae": round(mode_nmae.get("block", float("nan")), 6),
        "block_nmse": round(mode_nmse.get("block", float("nan")), 6),
        "tail_nmae": round(mode_nmae.get("tail", float("nan")), 6),
        "tail_nmse": round(mode_nmse.get("tail", float("nan")), 6),
    }


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    dataset_keys = resolve_datasets(args.datasets, cfg)
    mv_methods = resolve_mv_methods(args.methods)
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    for v in views:
        if v not in ("UV", "MV-sync", "MV-target"):
            raise ValueError(f"Unsupported view {v!r}; expected UV, MV-sync, or MV-target")

    modes, rates, test_seeds = evaluation_axes(args.modes, args.rates, args.seeds, args.max_origins)
    seeds = test_seeds if args.split == "test" else [42]
    if not dataset_keys or not views or not mv_methods or len(set(views)) != len(views) or len(set(mv_methods)) != len(mv_methods):
        raise ValueError("Select nonempty, distinct datasets, views, and methods")
    prepared_list = [load_multivariate_series(k, args.data_dir) for k in dataset_keys]
    if len({p.dataset_id for p in prepared_list}) != len(prepared_list):
        raise ValueError("Each dataset may be selected only once")
    buckets: dict[tuple[str, str, str, str, float, int], list[tuple[float, float]]] = defaultdict(list)

    for prep_mv in prepared_list:
        uv = prep_mv.univariate
        origins = (uv.test_origins if args.split == "test" else uv.validation_origins)[:args.max_origins]
        if not origins:
            continue

        print(
            f"[{prep_mv.paper_name:13s}] T={len(uv.series):8d}, C={prep_mv.mv_series.shape[1]:2d}, "
            f"P={prep_mv.period:5d}, origins={len(origins)}"
        )

        # Univariate OrthoBridge on the target channel
        if "UV" in views and len(uv.bank) > 0:
            ortho_runner = build_fitted_method(
                "ortho_calibrated",
                uv,
                backend="auto",
                shrinkage_map=dict(DEFAULT_CALIBRATION_SHRINKAGES),
            )
            tail_cache_ortho: dict[tuple[int, bytes], tuple[float, float]] = {}
            for seed in seeds:
                for mode in modes:
                    for rate in rates:
                        for origin in origins:
                            win = make_multivariate_masked_window(
                                prep_mv,
                                origin=origin,
                                mode=mode,
                                rate=rate,
                                seed=seed,
                                split=args.split,
                                view="MV-sync",
                            )
                            if not win.hidden.any() or not np.isfinite(win.raw_target_masked).any():
                                continue
                            ckey = (origin, win.hidden.tobytes()) if mode == "tail" else None
                            if ckey is not None and ckey in tail_cache_ortho:
                                sc_pair = tail_cache_ortho[ckey]
                            else:
                                rep_uv, _ = ortho_runner.impute_fn(
                                    win.raw_target_masked, win.inference_seed
                                )
                                sc = compute_metrics(
                                    rep_uv, win.target_truth, win.hidden, uv.score_scale
                                )
                                sc_pair = (sc["nmae"], sc["nmse"])
                                if ckey is not None:
                                    tail_cache_ortho[ckey] = sc_pair
                            buckets[("UV", "ortho_calibrated", uv.dataset_id, mode, rate, seed)].append(
                                sc_pair
                            )

        # Multivariate baselines fitted once on the training prefix and queried on MV-sync / MV-target
        mv_views = [v for v in views if v in ("MV-sync", "MV-target")]
        if mv_views:
            for method in mv_methods:
                runner = build_fitted_multivariate_method(
                    method,
                    prep_mv,
                    device="cpu" if method == "graph_laplacian" else args.device,
                    neural_epochs=args.neural_epochs,
                )
                for view in mv_views:
                    tail_cache: dict[tuple[int, bytes], tuple[float, float]] = {}
                    for seed in seeds:
                        for mode in modes:
                            for rate in rates:
                                for origin in origins:
                                    win = make_multivariate_masked_window(
                                        prep_mv,
                                        origin=origin,
                                        mode=mode,
                                        rate=rate,
                                        seed=seed,
                                        split=args.split,
                                        view=view,
                                    )
                                    if not win.hidden.any() or not np.isfinite(win.raw_target_masked).any():
                                        continue
                                    ckey = (
                                        (origin, win.hidden.tobytes())
                                        if (mode == "tail" and method != "csdi")
                                        else None
                                    )
                                    if ckey is not None and ckey in tail_cache:
                                        sc_pair = tail_cache[ckey]
                                    else:
                                        rep_mv, _ = runner.impute_fn(
                                            win.raw_mv_masked, win.inference_seed
                                        )
                                        sc = compute_metrics(
                                            rep_mv[:, 0], win.target_truth, win.hidden, uv.score_scale
                                        )
                                        sc_pair = (sc["nmae"], sc["nmse"])
                                        if ckey is not None:
                                            tail_cache[ckey] = sc_pair
                                    buckets[(view, method, uv.dataset_id, mode, rate, seed)].append(
                                        sc_pair
                                    )

                del runner

    dids = [p.dataset_id for p in prepared_list]
    summary_rows = []
    print("\n=== Multivariate Outage Comparison (Section 6.2, Table 4) ===")
    print(
        f"{'Setting':10s}  {'Method':18s}  {'Overall NMAE':>12s}  {'Overall NMSE':>12s}  "
        f"{'Block NMAE':>10s}  {'Tail NMAE':>10s}"
    )

    if "UV" in views:
        agg = aggregate_setting(buckets, "UV", "ortho_calibrated", dids, modes, rates, seeds)
        row = {"setting": "UV", "method": "ortho_calibrated", **agg}
        summary_rows.append(row)
        print(
            f"{'UV':10s}  {'ortho_calibrated':18s}  {row['overall_nmae']:12.4f}  "
            f"{row['overall_nmse']:12.4f}  {row['block_nmae']:10.4f}  {row['tail_nmae']:10.4f}"
        )

    for view in [v for v in views if v in ("MV-sync", "MV-target")]:
        view_rows = []
        for method in mv_methods:
            agg = aggregate_setting(buckets, view, method, dids, modes, rates, seeds)
            view_rows.append({"setting": view, "method": method, **agg})
        view_rows.sort(key=lambda r: r["overall_nmae"])
        for row in view_rows:
            summary_rows.append(row)
            print(
                f"{row['setting']:10s}  {row['method']:18s}  {row['overall_nmae']:12.4f}  "
                f"{row['overall_nmse']:12.4f}  {row['block_nmae']:10.4f}  {row['tail_nmae']:10.4f}"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_dataset = [
        {"dataset_id": did, "setting": row["setting"], "method": row["method"],
         **aggregate_setting(buckets, row["setting"], row["method"], [did], modes, rates, seeds)}
        for did in dids for row in summary_rows
    ]
    for row in [*per_dataset, *summary_rows]:
        for key, value in row.items():
            if isinstance(value, float) and not np.isfinite(value):
                row[key] = None
    with (args.output_dir / "mv_per_dataset.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_dataset[0]))
        writer.writeheader()
        writer.writerows(per_dataset)
    csv_path = args.output_dir / "mv_comparison_summary.csv"
    if summary_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    json_path = args.output_dir / "mv_comparison_summary.json"
    json_path.write_text(
        json.dumps(
            {"split": args.split, "datasets": dids, "modes": modes, "rates": rates, "seeds": seeds,
             "max_origins": args.max_origins, "results": summary_rows},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved multivariate comparison summary to {csv_path}")


if __name__ == "__main__":
    main()
