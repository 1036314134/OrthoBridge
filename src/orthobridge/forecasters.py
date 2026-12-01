"""Downstream 96-step foundation-model forecasters: Chronos-2, TimesFM3, and Moirai-2-Small.

Each backend takes complete, finite 512-step histories (produced by an imputer)
and returns float64 median point forecasts of shape ``[batch, horizon]``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_MODEL_IDS = {
    "chronos2": "amazon/chronos-2",
    "timesfm3": "google/timesfm-3.0-pytorch",
    "moirai2_small": "Salesforce/moirai-2.0-R-small",
}

# Pinned Hugging Face commits used to reproduce Section 6.4 in the paper.
DEFAULT_MODEL_REVISIONS = {
    "chronos2": "29ec3766d36d6f73f0696f85560a422f50e8498c",
    "timesfm3": "43046b85ec22d584a13f8098c2ed39c889e129c2",
    "moirai2_small": "30f43ff08c8494f4943ae1521e9d4e94a0fbb389",
}


def download_forecaster_checkpoint(
    model_key: str,
    target_dir: str | Path,
    *,
    revision: str | None = None,
) -> Path:
    """Download a pinned foundation-forecaster snapshot from Hugging Face into ``target_dir``."""
    if model_key not in DEFAULT_MODEL_IDS:
        raise ValueError(
            f"Unsupported forecaster {model_key!r}; choose from {tuple(DEFAULT_MODEL_IDS)}"
        )
    from huggingface_hub import snapshot_download

    dest = Path(target_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=DEFAULT_MODEL_IDS[model_key],
        revision=revision or DEFAULT_MODEL_REVISIONS[model_key],
        local_dir=str(dest),
        allow_patterns=["*.json", "*.safetensors", "*.yaml", "*.yml", "README.md", "LICENSE*"],
    )
    return dest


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
        raw_target = str(model_id_or_path) if model_id_or_path else DEFAULT_MODEL_IDS[model_key]
        local_candidate = Path(raw_target).expanduser()
        self.is_local_dir = local_candidate.is_dir()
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
        self._pipeline = None
        self._moirai_median_idx = 0

    def load(self) -> "FoundationForecaster":
        """Load the pretrained checkpoint onto ``self.device`` in evaluation mode."""
        import torch

        torch.set_num_threads(1)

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

        if self._pipeline is None:
            self.load()

        arr = np.asarray(histories, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if not np.isfinite(arr).all():
            raise ValueError("Forecaster inputs must be completely imputed finite histories")

        torch.manual_seed(int(seed))
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        outputs = []

        with torch.inference_mode():
            for start in range(0, len(arr), self.batch_size):
                batch = arr[start:start + self.batch_size].astype(np.float32)

                if self.model_key == "chronos2":
                    # Chronos-2 expects shape [batch, num_variates, context_length].
                    context = torch.as_tensor(batch[:, None, :], dtype=torch.float32)
                    _, quantiles = self._pipeline.predict_quantiles(
                        inputs=context,
                        prediction_length=self.horizon,
                        quantile_levels=[0.5],
                    )
                    median_pred = np.asarray(quantiles, dtype=np.float64).reshape(
                        len(batch), self.horizon
                    )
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

                outputs.append(median_pred)

        return np.concatenate(outputs, axis=0)
