"""Download pinned Hugging Face foundation-forecaster checkpoints for Section 6.4.

Fetches the exact model revisions evaluated in the paper into a local directory
(default: ``checkpoints/``) so ``scripts/run_downstream_forecast.py`` can run
completely offline via ``--checkpoints-dir checkpoints``.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("orthobridge") is None:
    sys.path.insert(0, str(ROOT / "src"))

from orthobridge.forecasters import (
    DEFAULT_MODEL_IDS,
    DEFAULT_MODEL_REVISIONS,
    download_forecaster_checkpoint,
    verify_forecaster_checkpoint,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for downloading pretrained forecasters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--forecasters",
        type=str,
        default="chronos2,timesfm3,moirai2_small",
        help="Comma-separated forecaster keys to download (chronos2,timesfm3,moirai2_small)",
    )
    parser.add_argument(
        "--output-dir",
        "--model-root",
        type=Path,
        default=Path(os.environ.get("ORTHOBRIDGE_MODEL_ROOT", ROOT / "checkpoints")),
        help="Local root directory where <output-dir>/<model_key>/ snapshots are stored",
    )
    parser.add_argument("--verify-only", action="store_true", help="Verify local file hashes offline")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    keys = [k.strip() for k in args.forecasters.split(",") if k.strip()]
    if not keys:
        raise ValueError("Select at least one forecaster")
    for key in keys:
        if key not in DEFAULT_MODEL_IDS:
            raise ValueError(
                f"Unsupported forecaster {key!r}; choose from {tuple(DEFAULT_MODEL_IDS)}"
            )

    for key in keys:
        repo_id = DEFAULT_MODEL_IDS[key]
        rev = DEFAULT_MODEL_REVISIONS[key]
        dest = args.output_dir / key
        print(f"{key} ({repo_id} @ {rev}) -> {dest}")
        saved = (verify_forecaster_checkpoint(key, dest) if args.verify_only else
                 download_forecaster_checkpoint(key, dest, revision=rev))
        print(f"  Verified local snapshot at {saved}")

    print(
        f"\nAll requested checkpoints are ready. Pass --checkpoints-dir {args.output_dir} "
        f"to scripts/run_downstream_forecast.py."
    )


if __name__ == "__main__":
    main()
