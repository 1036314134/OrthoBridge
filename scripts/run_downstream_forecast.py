"""Run downstream 96-step forecasting on masked and naturally incomplete series (Section 6.4).

Imputes 512-step historical contexts with each candidate imputer, feeds the
repaired histories into pretrained foundation forecasters (Chronos-2, TimesFM3,
Moirai-2-Small), and evaluates 96-step future trajectories under:
- ``controlled`` (Table 6 & Figure 6c): 20 principal datasets under block & tail masking.
- ``natural``    (Table 7 & Figure 6d): 5 naturally incomplete sensor streams with zero
  artificial masking.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orthobridge.baselines import ALL_SUPPORTED_METHODS, PAPER_14_METHODS, build_fitted_method
from orthobridge.forecasters import DEFAULT_MODEL_IDS, DEFAULT_MODEL_REVISIONS, FoundationForecaster
from orthobridge.protocol import (
    WINDOW_LENGTH,
    evaluation_mask_seed,
    load_benchmark_series,
    make_masked_window,
    stable_seed,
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


def parse_args() -> argparse.Namespace:
    """Parse command-line options for Section 6.4 downstream forecasting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/downstream_forecast.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--task",
        "--section",
        dest="task",
        choices=("controlled", "natural", "both", "6.4", "6.5", "6.6"),
        default="both",
        help="'controlled' (Table 6), 'natural' (Table 7), or 'both' (aliases: 6.5, 6.6, 6.4)",
    )
    parser.add_argument("--forecasters", type=str, default="chronos2,timesfm3,moirai2_small")
    parser.add_argument(
        "--methods",
        type=str,
        default="non_neural",
        help="Comma-separated methods or presets ('all14' for full paper tables, 'non_neural')",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="Optional comma-separated dataset subset for controlled forecasting",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="Optional root directory containing local <checkpoints-dir>/<forecaster>/ snapshots",
    )
    parser.add_argument("--chronos2-path", type=str, default=None, help="Local path or HF ID for Chronos-2")
    parser.add_argument("--timesfm3-path", type=str, default=None, help="Local path or HF ID for TimesFM3")
    parser.add_argument("--moirai2-path", type=str, default=None, help="Local path or HF ID for Moirai-2-Small")
    parser.add_argument("--neural-epochs", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/downstream_forecast")
    return parser.parse_args()


def resolve_methods(spec: str) -> list[str]:
    """Expand preset groups (``all14``, ``non_neural``) or validate explicit method names."""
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


def resolve_checkpoint(
    fk: str,
    cfg: dict,
    args: argparse.Namespace,
) -> tuple[str, str | None]:
    """Resolve model path/repo ID and pinned revision from CLI overrides or config."""
    cli_map = {
        "chronos2": args.chronos2_path,
        "timesfm3": args.timesfm3_path,
        "moirai2_small": args.moirai2_path,
    }
    if cli_map.get(fk):
        target = cli_map[fk]
    elif args.checkpoints_dir is not None and (args.checkpoints_dir / fk).is_dir():
        target = str((args.checkpoints_dir / fk).resolve())
    else:
        target = cfg["forecasters"].get(fk, DEFAULT_MODEL_IDS[fk])

    revisions = cfg.get("revisions", DEFAULT_MODEL_REVISIONS)
    rev = revisions.get(fk) if target == DEFAULT_MODEL_IDS[fk] else None
    return target, rev


def future_metrics(
    pred: np.ndarray,
    future_truth: np.ndarray,
    score_scale: float,
) -> tuple[float, float]:
    """Compute future-horizon (NMAE, NMSE) strictly over finite ground-truth timestamps."""
    finite = np.isfinite(future_truth)
    err = (pred[finite] - future_truth[finite]) / max(float(score_scale), 1e-6)
    return float(np.mean(np.abs(err))), float(np.mean(err ** 2))


def select_natural_test_origins(
    prep,
    stride: int = 608,
    cap: int = 30,
    val_reserve_max: int = 3,
) -> list[int]:
    """Select test-split origins containing natural sensor missingness and finite futures.

    Matches the paper's Section 6.4 natural-missingness protocol: retains all
    eligible registered ``test_origins``, reserves up to ``val_reserve_max``
    slots for diagnostic validation origins inside ``cap``, and fills the
    remaining budget with evenly spaced strided test origins.
    """
    series = prep.series
    horizon = 96

    def eligible(origin: int) -> bool:
        ctx = series[origin - WINDOW_LENGTH:origin]
        fut = series[origin:origin + horizon]
        return (
            ctx.size == WINDOW_LENGTH
            and 0 < np.isnan(ctx).sum() < WINDOW_LENGTH
            and fut.size == horizon
            and np.isfinite(fut).any()
        )

    registered = [o for o in prep.test_origins if eligible(o)]
    val_eligible = [o for o in prep.validation_origins if eligible(o)]
    extra = [
        o
        for o in range(prep.validation_end + WINDOW_LENGTH, len(series) - horizon + 1, stride)
        if o not in prep.test_origins and eligible(o)
    ]

    room = max(0, cap - len(registered))
    reserve = min(int(val_reserve_max), len(val_eligible), max(0, room - int(bool(extra))))
    test_budget = max(0, room - reserve)
    if len(extra) > test_budget and test_budget > 0:
        idx = np.linspace(0, len(extra) - 1, test_budget, dtype=int)
        extra = [extra[i] for i in idx]
    else:
        extra = extra[:test_budget]
    return registered + extra


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    methods = resolve_methods(args.methods)

    forecaster_keys = [k.strip() for k in args.forecasters.split(",") if k.strip()]
    for fk in forecaster_keys:
        if fk not in DEFAULT_MODEL_IDS:
            raise ValueError(f"Unsupported forecaster {fk!r}")

    forecasters = {}
    for fk in forecaster_keys:
        target, rev = resolve_checkpoint(fk, cfg, args)
        forecasters[fk] = FoundationForecaster(
            fk,
            model_id_or_path=target,
            revision=rev,
            device=args.device,
            horizon=int(cfg.get("forecast_horizon", 96)),
        )

    run_natural = args.task in ("natural", "both", "6.4", "6.6")
    run_controlled = args.task in ("controlled", "both", "6.4", "6.5")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "downstream_forecast_summary.json"
    results = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.is_file()
        else {}
    )

    # --- Natural Sensor Missingness (Section 6.4, Table 7 & Figure 6d) ---
    if run_natural:
        print("=== Natural Sensor Missingness 96-Step Forecasting (Section 6.4, Table 7) ===")
        nat_scores: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)

        for did in cfg["natural_missing_datasets"]:
            prep = load_benchmark_series(did, args.data_dir)
            if len(prep.bank) < 2:
                continue
            origins = select_natural_test_origins(
                prep,
                stride=int(cfg["supplemental_test_stride"]),
                cap=int(cfg["max_natural_origins_per_dataset"]),
                val_reserve_max=int(cfg.get("validation_diagnostic_reserve", 3)),
            )
            if not origins:
                continue

            print(f"[{prep.paper_name:13s}] natural test origins={len(origins)}, donors={len(prep.bank)}")
            runners = {
                m: build_fitted_method(
                    m, prep, device=args.device, neural_epochs=args.neural_epochs
                )
                for m in methods
            }
            for method, runner in runners.items():
                repaired_batch, futures = [], []
                for origin in origins:
                    raw_hist = prep.series[origin - WINDOW_LENGTH:origin].copy()
                    req_seed = stable_seed(
                        "inference", prep.metadata["array_id"], "test", int(origin), "block", 0.0, 42
                    )
                    rep_hist, _ = runner.impute_fn(raw_hist, req_seed)
                    repaired_batch.append(rep_hist)
                    futures.append(prep.series[origin:origin + 96].copy())

                histories = np.stack(repaired_batch)
                for fk, fc in forecasters.items():
                    preds = fc.predict(histories)
                    vals = [future_metrics(p, f, prep.score_scale) for p, f in zip(preds, futures)]
                    nat_scores[(fk, method)].append(
                        (statistics.fmean(v[0] for v in vals), statistics.fmean(v[1] for v in vals))
                    )

        nat_table = {}
        nat_csv_rows = []
        for method in methods:
            per_fk = {
                fk: {
                    "nmae": round(statistics.fmean(v[0] for v in nat_scores[(fk, method)]), 6),
                    "nmse": round(statistics.fmean(v[1] for v in nat_scores[(fk, method)]), 6),
                }
                for fk in forecaster_keys
                if nat_scores[(fk, method)]
            }
            avg_nmae = (
                round(statistics.fmean(v["nmae"] for v in per_fk.values()), 6)
                if per_fk
                else float("nan")
            )
            avg_nmse = (
                round(statistics.fmean(v["nmse"] for v in per_fk.values()), 6)
                if per_fk
                else float("nan")
            )
            nat_table[method] = {**per_fk, "avg_nmae": avg_nmae, "avg_nmse": avg_nmse}
            csv_row = {"method": method}
            for fk in forecaster_keys:
                if fk in per_fk:
                    csv_row[f"{fk}_nmae"] = per_fk[fk]["nmae"]
                    csv_row[f"{fk}_nmse"] = per_fk[fk]["nmse"]
            csv_row["avg_nmae"] = avg_nmae
            csv_row["avg_nmse"] = avg_nmse
            nat_csv_rows.append(csv_row)
            print(f"  {method:18s} -> avg_nmae={avg_nmae:.4f}, avg_nmse={avg_nmse:.4f}")

        nat_csv_rows.sort(key=lambda r: r["avg_nmae"])
        if nat_csv_rows:
            with (args.output_dir / "natural_forecast_summary.csv").open(
                "w", encoding="utf-8", newline=""
            ) as fh:
                writer = csv.DictWriter(fh, fieldnames=list(nat_csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(nat_csv_rows)
        results["natural_missing"] = nat_table

    # --- Controlled Block & Tail Missingness (Section 6.4, Table 6 & Figure 6c) ---
    if run_controlled:
        print("\n=== Controlled Block & Tail 96-Step Forecasting (Section 6.4, Table 6) ===")
        catalog = json.loads((args.data_dir / "datasets_metadata.json").read_text(encoding="utf-8"))
        dids = (
            [d.strip() for d in args.datasets.split(",") if d.strip()]
            if args.datasets
            else [d["dataset_id"] for d in catalog["datasets"] if d["in_principal_20"]]
        )

        # Store per-dataset, per-mode macro-averages (origins -> seeds -> rates).
        ctrl_ds_scores: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)

        for did in dids:
            prep = load_benchmark_series(did, args.data_dir)
            if len(prep.bank) == 0:
                continue

            print(f"[{prep.paper_name:13s}] controlled origins={len(prep.test_origins)}")
            runners = {
                m: build_fitted_method(
                    m, prep, device=args.device, neural_epochs=args.neural_epochs
                )
                for m in methods
            }
            for mode in ("block", "tail"):
                for method, runner in runners.items():
                    repaired_batch, futures, meta_keys = [], [], []
                    for seed in (42, 43, 44, 45, 46):
                        for rate in (0.1, 0.2, 0.3, 0.4, 0.5):
                            for origin in prep.test_origins:
                                fut = prep.series[origin:origin + 96]
                                if fut.size < 96 or not np.isfinite(fut).any():
                                    continue
                                win = make_masked_window(
                                    prep,
                                    origin=origin,
                                    mode=mode,
                                    rate=rate,
                                    seed=seed,
                                    split="test",
                                )
                                if not win.hidden.any() or not win.observed.any():
                                    continue
                                rep_hist, _ = runner.impute_fn(win.raw_masked, win.inference_seed)
                                repaired_batch.append(rep_hist)
                                futures.append(fut)
                                meta_keys.append((rate, seed))

                    if not repaired_batch:
                        continue
                    histories = np.stack(repaired_batch)
                    for fk, fc in forecasters.items():
                        preds = fc.predict(histories)
                        cond_buckets: dict[tuple[float, int], list[tuple[float, float]]] = defaultdict(list)
                        for (rate, seed), p, f in zip(meta_keys, preds, futures):
                            cond_buckets[(rate, seed)].append(future_metrics(p, f, prep.score_scale))

                        rate_nmae, rate_nmse = [], []
                        for rate in (0.1, 0.2, 0.3, 0.4, 0.5):
                            s_nmae, s_nmse = [], []
                            for seed in (42, 43, 44, 45, 46):
                                vals = cond_buckets.get((rate, seed), [])
                                if vals:
                                    s_nmae.append(statistics.fmean(v[0] for v in vals))
                                    s_nmse.append(statistics.fmean(v[1] for v in vals))
                            if s_nmae:
                                rate_nmae.append(statistics.fmean(s_nmae))
                                rate_nmse.append(statistics.fmean(s_nmse))
                        if rate_nmae:
                            ctrl_ds_scores[(fk, method, mode)].append(
                                (statistics.fmean(rate_nmae), statistics.fmean(rate_nmse))
                            )

        ctrl_table = {}
        ctrl_csv_rows = []
        for method in methods:
            ctrl_table[method] = {}
            csv_row: dict[str, float | str] = {"method": method}
            all_nmaes, tail_nmaes, all_nmses, tail_nmses = [], [], [], []
            for fk in forecaster_keys:
                b_list = ctrl_ds_scores[(fk, method, "block")]
                t_list = ctrl_ds_scores[(fk, method, "tail")]
                if b_list and t_list:
                    b_nmae = statistics.fmean(v[0] for v in b_list)
                    b_nmse = statistics.fmean(v[1] for v in b_list)
                    t_nmae = statistics.fmean(v[0] for v in t_list)
                    t_nmse = statistics.fmean(v[1] for v in t_list)
                    a_nmae = 0.5 * (b_nmae + t_nmae)
                    a_nmse = 0.5 * (b_nmse + t_nmse)
                    ctrl_table[method][fk] = {
                        "all_nmae": round(a_nmae, 6),
                        "tail_nmae": round(t_nmae, 6),
                        "block_nmae": round(b_nmae, 6),
                        "all_nmse": round(a_nmse, 6),
                        "tail_nmse": round(t_nmse, 6),
                        "block_nmse": round(b_nmse, 6),
                    }
                    csv_row[f"{fk}_all_nmae"] = round(a_nmae, 6)
                    csv_row[f"{fk}_tail_nmae"] = round(t_nmae, 6)
                    csv_row[f"{fk}_all_nmse"] = round(a_nmse, 6)
                    csv_row[f"{fk}_tail_nmse"] = round(t_nmse, 6)
                    all_nmaes.append(a_nmae)
                    tail_nmaes.append(t_nmae)
                    all_nmses.append(a_nmse)
                    tail_nmses.append(t_nmse)
            if all_nmaes:
                ctrl_table[method]["avg"] = {
                    "all_nmae": round(statistics.fmean(all_nmaes), 6),
                    "tail_nmae": round(statistics.fmean(tail_nmaes), 6),
                    "all_nmse": round(statistics.fmean(all_nmses), 6),
                    "tail_nmse": round(statistics.fmean(tail_nmses), 6),
                }
                csv_row["avg_all_nmae"] = ctrl_table[method]["avg"]["all_nmae"]
                csv_row["avg_tail_nmae"] = ctrl_table[method]["avg"]["tail_nmae"]
                csv_row["avg_all_nmse"] = ctrl_table[method]["avg"]["all_nmse"]
                csv_row["avg_tail_nmse"] = ctrl_table[method]["avg"]["tail_nmse"]
                ctrl_csv_rows.append(csv_row)
                print(
                    f"  {method:18s} -> avg_all_nmae={csv_row['avg_all_nmae']:.4f}, "
                    f"avg_tail_nmae={csv_row['avg_tail_nmae']:.4f}"
                )

        ctrl_csv_rows.sort(key=lambda r: float(r["avg_all_nmae"]))
        if ctrl_csv_rows:
            with (args.output_dir / "controlled_forecast_summary.csv").open(
                "w", encoding="utf-8", newline=""
            ) as fh:
                writer = csv.DictWriter(fh, fieldnames=list(ctrl_csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(ctrl_csv_rows)
        results["controlled_missing"] = ctrl_table

    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved downstream forecast summary to {out_path}")


if __name__ == "__main__":
    main()
