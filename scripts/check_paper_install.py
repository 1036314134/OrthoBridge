"""Validate paper method IDs, installed implementations, and packaged TimeMixer sources."""

import argparse
from dataclasses import replace
import importlib
import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from orthobridge.baselines import ALL_SUPPORTED_METHODS, PAPER_14_METHODS, build_fitted_method
from orthobridge.baselines.neural import NEURAL_METHODS
from orthobridge.forecasters import MODEL_SPECS
from orthobridge.protocol import compute_metrics, load_benchmark_series, make_masked_window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise-neural", action="store_true",
                        help="Fit each neural baseline on two real training windows for one CPU epoch")
    args = parser.parse_args()
    configs = Path(__file__).resolve().parents[1] / "configs"
    inventory = json.loads((configs / "release_inventory.json").read_text(encoding="utf-8"))
    benchmark = json.loads((configs / "benchmark_20datasets.json").read_text(encoding="utf-8"))
    if tuple(benchmark["methods"]) != PAPER_14_METHODS:
        raise ValueError("Main benchmark config and fitted-method registry disagree")
    expected = set(ALL_SUPPORTED_METHODS) | {"edtwbi"}
    if set(inventory["baselines"]) | set(inventory["ablations"]) != expected:
        raise ValueError("Release inventory and method registry disagree")
    if set(inventory["models"]) != set(MODEL_SPECS):
        raise ValueError("Release inventory and model manifest disagree")
    for section in ("baselines", "ablations", "models"):
        for key, spec in inventory[section].items():
            module, name = spec["target"].split(":")
            if not callable(getattr(importlib.import_module(module), name)):
                raise TypeError(f"{key}: installed target is not callable")
    vendor = files("orthobridge.baselines").joinpath("timemixer", "source",
        "e24610583b36fdd8c76cc17a8df4e65759a5f460")
    for path in ("LICENSE", "models/TimeMixer.py", "layers/Embed.py"):
        if not vendor.joinpath(*path.split("/")).is_file():
            raise FileNotFoundError(path)
    print(f"{len(expected)} method/control/example IDs and {len(MODEL_SPECS)} forecasters resolved")
    if args.exercise_neural:
        series = load_benchmark_series("Exchange", configs.parent / "data")
        small = replace(series, all_training_starts=series.donor_starts[:2])
        window = make_masked_window(small, small.test_origins[0], "block", 0.1)
        for method in NEURAL_METHODS:
            fitted = build_fitted_method(method, small, device="cpu", neural_epochs=1)
            values, _ = fitted.impute_fn(window.raw_masked, window.inference_seed)
            np.testing.assert_array_equal(values[window.observed].view("u8"),
                                          window.truth[window.observed].view("u8"))
            scores = compute_metrics(values, window.truth, window.hidden, small.score_scale)
            print(f"{method}: one-epoch CPU smoke NMAE={scores['nmae']:.6f}", flush=True)


if __name__ == "__main__":
    main()
