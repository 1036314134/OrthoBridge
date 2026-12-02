"""Downstream 96-step foundation-model forecasters: Chronos-2, TimesFM3, and Moirai-2-Small.

Each backend takes complete, finite 512-step histories (produced by an imputer)
and returns float64 median point forecasts of shape ``[batch, horizon]``.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path

import numpy as np

def _load_model_specs() -> dict:
    here = Path(__file__).resolve()
    shared = Path("share/orthobridge/configs/paper_models.json")
    if here.parents[1].name == "src":
        path = here.parents[2] / "configs/paper_models.json"
    elif (here.parents[1] / shared).is_file():  # pip --target relocates data beside the package.
        path = here.parents[1] / shared
    else:
        dist = distribution("orthobridge")
        path = next((dist.locate_file(f) for f in dist.files or () if f.parts[-4:] == shared.parts), None)
    if path is not None and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))["models"]
    raise FileNotFoundError("Reinstall OrthoBridge with its paper_models.json manifest")


MODEL_SPECS = _load_model_specs()
DEFAULT_MODEL_IDS = {key: row["repo_id"] for key, row in MODEL_SPECS.items()}
DEFAULT_MODEL_REVISIONS = {key: row["revision"] for key, row in MODEL_SPECS.items()}


def verify_forecaster_checkpoint(model_key: str, directory: str | Path) -> Path:
    """Verify all inference files before using a local or downloaded checkpoint."""
    root = Path(directory).expanduser().resolve(strict=True)
    for name, expected in MODEL_SPECS[model_key]["files"].items():
        sha = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
        if sha.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {model_key}: {root / name}")
    return root


def download_forecaster_checkpoint(
    model_key: str,
    target_dir: str | Path | None,
    *,
    revision: str | None = None,
) -> Path:
    """Download a pinned foundation-forecaster snapshot from Hugging Face into ``target_dir``."""
    if model_key not in DEFAULT_MODEL_IDS:
        raise ValueError(
            f"Unsupported forecaster {model_key!r}; choose from {tuple(DEFAULT_MODEL_IDS)}"
        )
    from huggingface_hub import snapshot_download

    if revision is not None and revision != DEFAULT_MODEL_REVISIONS[model_key]:
        raise ValueError(f"Revision differs from the paper checkpoint for {model_key}")
    dest = snapshot_download(
        repo_id=DEFAULT_MODEL_IDS[model_key],
        revision=revision or DEFAULT_MODEL_REVISIONS[model_key],
        local_dir=str(Path(target_dir).expanduser().resolve()) if target_dir is not None else None,
        allow_patterns=[*MODEL_SPECS[model_key]["files"], "README.md", "LICENSE*"],
    )
    return verify_forecaster_checkpoint(model_key, dest)


class FoundationForecaster:
    """Unified wrapper producing median multi-step forecasts from imputed histories."""

    def __init__(
        self,
        model_key: str,
        *,
        model_id_or_path: str | Path | None = None,
        revision: str | None = None,
        device: str = "cuda:0",
        horizon: int = 96,
        batch_size: int = 8,
    ):
        if model_key not in DEFAULT_MODEL_IDS:
            raise ValueError(
                f"Unsupported forecaster {model_key!r}; choose from {tuple(DEFAULT_MODEL_IDS)}"
            )
        self.model_key = model_key
        if model_id_or_path is None and os.environ.get("ORTHOBRIDGE_MODEL_ROOT"):
            model_id_or_path = Path(os.environ["ORTHOBRIDGE_MODEL_ROOT"]) / model_key
        raw_target = str(model_id_or_path) if model_id_or_path else DEFAULT_MODEL_IDS[model_key]
        local_candidate = Path(raw_target).expanduser()
        self.is_local_dir = local_candidate.is_dir()
        if not self.is_local_dir and (isinstance(model_id_or_path, Path) or local_candidate.is_absolute()
                                      or raw_target.startswith((".", "~")) or "\\" in raw_target):
            raise FileNotFoundError(f"Local checkpoint directory does not exist: {local_candidate}")
        self.model_id = str(local_candidate.resolve()) if self.is_local_dir else raw_target
        if self.is_local_dir:
            self.revision = None
        elif revision is not None:
            self.revision = revision
        elif self.model_id == DEFAULT_MODEL_IDS[model_key]:
            self.revision = DEFAULT_MODEL_REVISIONS[model_key]
        else:
            self.revision = None

        self.device = device
        self.horizon = int(horizon)
        self.batch_size = int(batch_size)
        if min(self.horizon, self.batch_size) < 1:
            raise ValueError("Horizon and batch size must be positive")
        self._pipeline = None
        self._moirai_median_idx = 0

    def load(self) -> "FoundationForecaster":
        """Load the pretrained checkpoint onto ``self.device`` in evaluation mode."""
        import torch

        torch.set_num_threads(1)

        if self.is_local_dir:
            verify_forecaster_checkpoint(self.model_key, self.model_id)
        elif self.model_id == DEFAULT_MODEL_IDS[self.model_key]:
            self.model_id = str(download_forecaster_checkpoint(
                self.model_key, None, revision=self.revision))
            self.is_local_dir = True

        if self.model_key == "chronos2":
            from chronos import BaseChronosPipeline

            load_kwargs: dict = {
                "device_map": self.device,
                "torch_dtype": torch.float32,
            }
            if self.is_local_dir:
                load_kwargs["local_files_only"] = True
            elif self.revision is not None:
                load_kwargs["revision"] = self.revision
            self._pipeline = BaseChronosPipeline.from_pretrained(self.model_id, **load_kwargs)
            self._pipeline.model.eval().requires_grad_(False)
        elif self.model_key == "timesfm3":
            from timesfm3.torch.timesfm3_forecaster import TimesFM3Forecaster

            load_kwargs = {"device": self.device}
            if self.is_local_dir:
                load_kwargs["local_files_only"] = True
            elif self.revision is not None:
                load_kwargs["revision"] = self.revision
            pipeline = TimesFM3Forecaster.from_pretrained(self.model_id, **load_kwargs)
            if pipeline.config.quantiles[pipeline.config.median_quantile_index] != 0.5:
                raise ValueError("TimesFM3 must return the median forecast")
            pipeline.model.eval().requires_grad_(False)
            self._pipeline = pipeline
        else:
            from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

            load_kwargs = {"map_location": "cpu"}
            if self.is_local_dir:
                load_kwargs["local_files_only"] = True
            elif self.revision is not None:
                load_kwargs["revision"] = self.revision
            module = Moirai2Module.from_pretrained(self.model_id, **load_kwargs)
            quantiles = list(module.quantile_levels)
            if 0.5 not in quantiles:
                raise ValueError("Moirai-2 checkpoint must include the 0.5 median quantile")
            self._moirai_median_idx = quantiles.index(0.5)
            self._pipeline = (
                Moirai2Forecast(
                    module=module,
                    prediction_length=self.horizon,
                    context_length=512,
                    target_dim=1,
                    feat_dynamic_real_dim=0,
                    past_feat_dynamic_real_dim=0,
                )
                .to(device=self.device, dtype=torch.float32)
                .eval()
                .requires_grad_(False)
            )

        return self

    def predict(self, histories: np.ndarray, seed: int = 42) -> np.ndarray:
        """Forecast ``[B, horizon]`` median trajectories from finite ``[B, 512]`` histories."""
        import torch

        arr = np.asarray(histories, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != 512 or not np.isfinite(arr).all():
            raise ValueError("Forecaster inputs must be completely imputed finite histories")
        if not len(arr):
            return np.empty((0, self.horizon), dtype=np.float64)
        if self._pipeline is None:
            self.load()

        torch.manual_seed(int(seed))
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        outputs = []

        start = 0
        batch_size = self.batch_size
        with torch.inference_mode():
            while start < len(arr):
                batch = arr[start:start + batch_size].astype(np.float32)
                try:
                    median_pred = self._predict_batch(batch)
                except torch.cuda.OutOfMemoryError:
                    if not self.device.startswith("cuda") or len(batch) == 1:
                        raise
                    batch_size = max(1, len(batch) // 2)
                else:
                    if median_pred.shape != (len(batch), self.horizon) or not np.isfinite(median_pred).all():
                        raise ValueError(f"{self.model_key} returned an invalid median forecast")
                    outputs.append(median_pred.astype(np.float64, copy=False))
                    start += len(batch)
                    continue
                # Release failed allocations after leaving the exception scope.
                torch.cuda.empty_cache()
        return np.concatenate(outputs, axis=0)

    def _predict_batch(self, batch: np.ndarray) -> np.ndarray:
        import torch

        if self.model_key == "chronos2":
            # Chronos-2 expects shape [batch, num_variates, context_length].
            context = torch.as_tensor(batch[:, None, :], dtype=torch.float32)
            quantiles, _ = self._pipeline.predict_quantiles(
                inputs=context,
                prediction_length=self.horizon,
                quantile_levels=[0.5],
            )
            median_pred = np.stack([q[0, :, 0].detach().cpu().numpy() for q in quantiles])
        elif self.model_key == "timesfm3":
            forecasts = self._pipeline.predict_batch(
                contexts=list(batch),
                horizon=self.horizon,
            )
            median_pred = np.stack([output.forecast for output in forecasts]).astype(
                np.float64
            )
        else:
            # Moirai-2 expects [batch, context_length, target_dim] plus observation/pad masks.
            past = torch.as_tensor(batch[:, :, None], dtype=torch.float32, device=self.device)
            observed = torch.ones_like(past, dtype=torch.bool)
            is_pad = torch.zeros(
                (len(batch), batch.shape[1]), dtype=torch.bool, device=self.device
            )
            preds = self._pipeline(
                past_target=past,
                past_observed_target=observed,
                past_is_pad=is_pad,
            )
            samples = preds.detach().cpu().numpy()
            if samples.ndim == 4:
                samples = samples[..., 0]
            median_pred = samples[:, self._moirai_median_idx, :].astype(np.float64)
        return median_pred
