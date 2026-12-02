"""Recompute the numerical examples in Figures 1 and 4 from the bundled series."""

import argparse
import json
from pathlib import Path

import numpy as np

from orthobridge import OrthoBridgeIndex, load_benchmark_series
from orthobridge.baselines.classical import linear_impute, seasonal_impute
from orthobridge.baselines.edtwbi import two_sided_dtw
from orthobridge.baselines.retrieval import retrieval_impute


def ercot_example(data_dir):
    prep = load_benchmark_series("ERCOT", data_dir)
    origin, length = 143961, 96
    truth = prep.series[origin-length:origin] / 1000  # MW to GW
    starts = prep.donor_starts[:64]
    bank = np.stack([prep.series[s:s+length] for s in starts]) / 1000
    gaps = {"g1": (28, 52), "g2": (68, 96)}
    curves, errors = {}, {}
    for label, (left, right) in gaps.items():
        masked = truth.copy()
        masked[left:right] = np.nan
        predictions = {"linear": linear_impute(masked),
                       "seasonal": seasonal_impute(masked, prep.period)}
        if label == "g1":
            predictions["edtwbi"], matches = two_sided_dtw(masked, bank, left, right)
        else:
            predictions["observed_knn"] = retrieval_impute(masked, bank, "observed_knn")
        for method, values in predictions.items():
            key = f"{label}_{method}"
            curves[key] = values.tolist()
            errors[key] = float(np.mean(np.abs(values[left:right] - truth[left:right])))
    # The eight-row subtree illustrates how coordinate boxes discard row identity.
    left, right = gaps["g1"]
    node = bank[:8]
    inside, anchor = node[:, left:right], node[:, [left - 1]]
    shifted = np.ptp(inside - anchor, axis=0)
    box = np.ptp(inside, axis=0) + np.ptp(anchor)
    return {"origin": origin, "gaps": gaps, "donor_starts": starts.tolist(),
            "truth_gw": truth.tolist(), "repairs_gw": curves, "mae_gw": errors,
            "dtw_matches": matches, "left_jump_gw": curves["g1_edtwbi"][left] - truth[left-1],
            "bounds_gw": {"shifted": shifted.tolist(), "box": box.tolist(),
                          "mean_shifted": float(shifted.mean()), "mean_box": float(box.mean()),
                          "ratio_of_means": float(box.mean()/shifted.mean()),
                          "mean_pointwise_ratio": float(np.mean(box/shifted))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/paper_examples"))
    args = parser.parse_args()
    results = {"ercot": ercot_example(args.data_dir), "decomposition": {}}
    displayed = {"Seattle-Loop": (12, 0, 72), "Exchange": (350, 452, 512)}
    for name in ("Seattle-Loop", "Solar-1h", "Exchange"):
        prep = load_benchmark_series(name, args.data_dir)
        index = OrthoBridgeIndex(prep.bank, period=prep.period)
        record = {"period": prep.period, "seasonal_strength": float(index.seasonal_strength),
                  "phi": float(index.phi)}
        if name in displayed:
            row, start, stop = displayed[name]
            raw = prep.bank[row, start:stop]
            anomaly = index.z_bank[row, start:stop]
            record.update(donor_start=int(prep.donor_starts[row]), interval=[start, stop],
                          y=raw.tolist(), offset=(raw-anomaly).tolist(), z=anomaly.tolist())
        results["decomposition"][name] = record
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "paper_examples.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
