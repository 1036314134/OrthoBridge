"""Integrity checks for the public benchmark archives and their evaluation splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_array(values: np.ndarray, row: dict, *, multivariate: bool = False) -> None:
    key = row["dataset_id"]
    shape = (row["length"], row["mv_channels"]) if multivariate else (row["length"],)
    field = "mv_float64_sha256" if multivariate else "float64_sha256"
    if values.dtype != np.dtype("<f8") or values.shape != shape:
        raise ValueError(f"{key}: expected little-endian float64 {shape}, got {values.dtype} {values.shape}")
    if hashlib.sha256(np.ascontiguousarray(values)).hexdigest() != row[field]:
        raise ValueError(f"{key}: {field} mismatch")


def verify_data(root: Path, manifest: dict | None = None) -> None:
    if manifest is None:
        manifest = json.loads((root / "datasets_metadata.json").read_text(encoding="utf-8"))
    rows = manifest["datasets"]
    paths = []
    for prefix in ("", "mv_"):
        path = root / manifest[prefix + "archive_file"]
        if file_sha256(path) != manifest[prefix + "archive_sha256"]:
            raise ValueError(f"{path.name}: archive SHA-256 mismatch")
        paths.append(path)
    window, horizon = manifest["window_length"], manifest["forecast_horizon"]
    with np.load(paths[0], allow_pickle=False) as uv, np.load(paths[1], allow_pickle=False) as mv:
        keys = [row["dataset_id"] for row in rows]
        mv_keys = [row["dataset_id"] for row in rows if row["in_multivariate_10"]]
        counts = {"total_series_count": len(keys), "multivariate_benchmark_count": len(mv_keys),
                  "principal_benchmark_count": sum(row["in_principal_20"] for row in rows),
                  "natural_missing_count": sum(row["in_natural_missing_5"] for row in rows)}
        if any(manifest[name] != count for name, count in counts.items()):
            raise ValueError("Benchmark panel counts differ from the dataset inventory")
        if (len(set(keys)) != len(keys) or sorted(uv.files) != sorted(keys)
                or sorted(mv.files) != sorted(mv_keys)):
            raise ValueError("Archive membership differs from the dataset inventory")
        for row in rows:
            key = row["dataset_id"]
            target = uv[key]
            check_array(target, row)
            if row["in_natural_missing_5"] and not np.isnan(target).any():
                raise ValueError(f"{key}: natural-missing panel has no missing observations")
            size = len(target)
            train, validation = int(0.7 * size), int(0.8 * size)
            splits = {"fit": [0, train - window], "train": [0, train],
                      "validation": [train, validation], "test": [validation, size]}
            if (row["splits"] != splits or row["train_end"] != train
                    or row["validation_end"] != validation or row["fit_end"] != train - window):
                raise ValueError(f"{key}: inconsistent split boundaries")
            for split in ("validation", "test"):
                low, high = splits[split]
                origins = row[split + "_origins"]
                if (not origins or sorted(set(origins)) != origins
                        or any(o < max(window, low) or o + horizon > high for o in origins)):
                    raise ValueError(f"{key}: invalid {split} forecast origins")
            if row["in_multivariate_10"]:
                matrix = mv[key]
                check_array(matrix, row, multivariate=True)
                if (len(row["mv_channel_names"]) != matrix.shape[1]
                        or not np.array_equal(matrix[:, 0].view("<u8"), target.view("<u8"))):
                    raise ValueError(f"{key}: multivariate target or channel inventory mismatch")
