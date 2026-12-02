"""Verify the bundled panels or reconstruct both archives from pinned public sources."""

from __future__ import annotations

import argparse
import csv
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen
import zipfile

import numpy as np

from orthobridge.benchmark_data import check_array, file_sha256, verify_data
from orthobridge.protocol import training_starts


def source_file(spec: dict, cache: Path) -> Path:
    """The content-addressed cache also accepts offline files named by their SHA-256."""
    digest = spec["source_sha256"]
    path = cache / digest
    if path.exists():
        if path.stat().st_size != spec["source_bytes"] or file_sha256(path) != digest:
            raise ValueError(f"Corrupted cached source: {path}")
        return path
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {spec['path']} ({spec['source_bytes']:,} bytes)", flush=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        part = Path(tmp) / "download"
        with urlopen(spec["download_url"], timeout=120) as remote, part.open("wb") as out:
            shutil.copyfileobj(remote, out, length=1024 * 1024)
        if part.stat().st_size != spec["source_bytes"] or file_sha256(part) != digest:
            raise ValueError(f"Source size or SHA-256 mismatch for {spec['path']}")
        part.replace(path)
    return path


def source_matrix(path: Path, row: dict) -> np.ndarray:
    """Return the frozen target and any selected auxiliary channels in paper order."""
    spec = row["source"]
    suffix = Path(spec["path"]).suffix
    names = row["channels"]
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["id", *names],
                                                       use_threads=False):
            for index, value in enumerate(batch.column("id").to_pylist()):
                if value == spec["record_id"]:
                    return np.column_stack([batch.column(name)[index].as_py() for name in names]).astype("<f8")
        raise ValueError(f"Missing Parquet record {spec['record_id']}")
    if suffix == ".arrow":
        import pyarrow as pa

        index = int(row["source_record_key"])
        with pa.memory_map(str(path), "r") as stream:
            for batch in pa.ipc.open_stream(stream):
                if index >= batch.num_rows:
                    index -= batch.num_rows
                    continue
                record = batch.slice(index, 1).to_pylist()[0]
                if str(record["item_id"]) != spec["record_id"]:
                    raise ValueError(f"Unexpected Arrow record at {row['source_record_key']}")
                values = np.atleast_2d(np.asarray(record["target"], dtype="<f8"))
                fields = record.get("variate_names") or [f"target_{i}" for i in range(len(values))]
                channels = dict(zip(fields, values))
                for i, vector in enumerate(record.get("past_feat_dynamic_real", [])):
                    channels[f"past_feat_dynamic_real_{i}"] = vector
                return np.column_stack([channels[name] for name in names]).astype("<f8", copy=False)
        raise ValueError(f"Missing Arrow record {row['source_record_key']}")
    with zipfile.ZipFile(path) as archive, archive.open(spec["zip_member"]) as member:
        if spec["zip_member"].endswith(".csv"):
            import pandas as pd

            # The torque member has time and speed before its seven published signals.
            return pd.read_csv(member, header=None, usecols=range(2, 9), dtype="<f8").to_numpy()
        # Monash TSF rows begin with attributes separated by colons; the last
        # field is a comma-delimited series with '?' for natural missing values.
        for line in member:
            if line.strip().lower() == b"@data":
                break
        for line in member:
            line = line.strip()
            if line.partition(b":")[0] == spec["record_id"].encode("ascii"):
                samples = line.rsplit(b":", 1)[1].replace(b"?", b"nan")
                return np.fromstring(samples, dtype="<f8", sep=",")[:, None]
    raise ValueError(f"Missing TSF record {spec['record_id']}")


def rebuild(metadata: Path, destination: Path, cache: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Choose a new directory for the rebuilt panel: {destination}")
    requirements = "python -m pip install pyarrow==24.0.0 pandas==2.2.3"
    try:
        arrow_major = int(version("pyarrow").split(".", 1)[0])
        version("pandas")
    except PackageNotFoundError as exc:
        raise ValueError(f"Rebuild dependencies are missing. Run: {requirements}") from exc
    if arrow_major < 24:
        raise ValueError(f"The source Parquet shards require a recent reader. Run: {requirements}")
    manifest = json.loads(metadata.read_text(encoding="utf-8"))
    uv, mv = {}, {}
    for row in manifest["datasets"]:
        key = row["dataset_id"]
        path = source_file(row["source"], cache)
        matrix = np.ascontiguousarray(source_matrix(path, row), dtype="<f8")
        uv[key] = np.ascontiguousarray(matrix[:, 0])
        check_array(uv[key], row)
        if row["in_multivariate_10"]:
            check_array(matrix, row, multivariate=True)
            mv[key] = matrix
        print(f"Reconstructed {key}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        ready = Path(tmp) / "data"
        ready.mkdir()
        for key, arrays in (("archive_file", uv), ("mv_archive_file", mv)):
            path = ready / manifest[key]
            with zipfile.ZipFile(path, "w") as archive:
                for name, values in arrays.items():
                    info = zipfile.ZipInfo(name + ".npy")
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.create_system = 0
                    info.create_version = info.extract_version = 45  # ZIP64, including on Python 3.10
                    with archive.open(info, "w", force_zip64=True) as stream:
                        np.lib.format.write_array(stream, values, version=(1, 0), allow_pickle=False)
                offsets = [entry.header_offset for entry in archive.infolist()]
            # Older zipfile writers also store the small sizes in the 32-bit
            # slots. The distributed ZIP64 headers use sentinels there; the
            # actual sizes are already present in each ZIP64 extra field.
            with path.open("r+b") as stream:
                for offset in offsets:
                    stream.seek(offset + 18)
                    stream.write(b"\xff" * 8)
            # DEFLATE implementations may emit different byte streams from
            # identical NPY members. Keep both transport digests in that case.
            hash_key = key.replace("file", "sha256")
            actual = file_sha256(path)
            if actual != manifest[hash_key]:
                print(f"{path.name}: alternative DEFLATE encoding; all member hashes verified")
                manifest.setdefault("distributed_archive_digests", {})[path.name] = manifest[hash_key]
                manifest[hash_key] = actual
        (ready / metadata.name).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
        verify_data(ready, manifest)
        ready.rename(destination)


def write_dataset_summary(data_dir: Path, output: Path) -> None:
    """Compute Table 2 lengths and complete donor counts from the bundled series."""
    manifest = json.loads((data_dir / "datasets_metadata.json").read_text(encoding="utf-8"))
    window = manifest["window_length"]
    records = []
    with np.load(data_dir / manifest["archive_file"], allow_pickle=False) as archive:
        for row in manifest["datasets"]:
            if not row["in_principal_20"]:
                continue
            target = archive[row["dataset_id"]]
            starts = training_starts(target, row["fit_end"], window)
            count = sum(bool(np.isfinite(target[i:i + window]).all()) for i in starts)
            if row["donor_count"] != count:
                raise ValueError(f"{row['dataset_id']}: complete training donor count differs from metadata")
            records.append((row["paper_name"], row["domain"], len(target), row["frequency"],
                            row["period"], count, row["description"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "domain", "length", "frequency", "period", "donor_count", "description"))
        writer.writerows(records)
    print(f"Wrote {len(records)} principal datasets to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data",
                        help="Directory containing datasets_metadata.json and the distributed NPZs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Check both packed panels (default)")
    mode.add_argument("--rebuild", type=Path, metavar="NEW_DIRECTORY",
                      help="Download public source objects and reproduce the archived panels")
    parser.add_argument("--source-cache", type=Path, help="Directory for SHA-256-named source objects")
    parser.add_argument("--summary-csv", type=Path, help="Write the Table 2 dataset statistics to a CSV file")
    args = parser.parse_args()
    if args.rebuild and not args.source_cache:
        parser.error("--rebuild requires --source-cache (the full motor source is over 6 GB)")
    if args.source_cache and not args.rebuild:
        parser.error("--source-cache is used with --rebuild")
    if args.rebuild:
        rebuild(args.data_dir / "datasets_metadata.json", args.rebuild, args.source_cache)
    else:
        verify_data(args.data_dir)
    root = args.rebuild or args.data_dir
    print(f"Verified both benchmark archives in {root}")
    if args.summary_csv:
        write_dataset_summary(root, args.summary_csv)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(f"Data preparation failed: {exc}")
