"""
deep_learning/prediction.py - Loads the trained PyTorch checkpoints and runs
real inference for CNN, DANN and CNCL-IR.

* Models are loaded lazily, once, and cached (never trained at request time).
* Checkpoints are the files written by the notebook / train_models.py:
  {"model_state_dict": ..., "class_names": [...], "history": {...}}.
* Inference runs on CPU by default (INFERENCE_DEVICE=cpu) - no GPU required.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch

from deep_learning.cncl_ir_model import CNCLIR
from deep_learning.cnn_model import CNN
from deep_learning.dann_model import DANN
from deep_learning.pretrained_model import PretrainedExpressionModel

log = logging.getLogger(__name__)

MODEL_CLASSES = {"cnn": CNN, "dann": DANN, "cncl-ir": CNCLIR, "vit": PretrainedExpressionModel}


class ModelNotAvailableError(RuntimeError):
    """Checkpoint file missing or unusable. The message is safe to show to users."""


@dataclass
class LoadedModel:
    model: torch.nn.Module
    class_names: list
    mtime: float
    checkpoint_meta: dict


def read_checkpoint(path: Path, allow_unsafe_fallback=True):
    """torch.load that prefers the safe weights_only mode."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as safe_exc:
        if not allow_unsafe_fallback:
            raise
        log.warning("weights_only load failed for %s (%s); retrying with weights_only=False. "
                    "Only do this for checkpoints you trained yourself.", path.name, safe_exc)
        return torch.load(path, map_location="cpu", weights_only=False)


class ModelRegistry:
    def __init__(self, config):
        self.config = config
        self.default_classes = list(config.get("EMOTION_CLASSES"))
        self._cache: Dict[str, LoadedModel] = {}
        self._lock = threading.Lock()
        self.device = self._select_device(config.get("INFERENCE_DEVICE", "cpu"))
        threads = config.get("TORCH_NUM_THREADS", 0)
        if threads:
            torch.set_num_threads(int(threads))

    @staticmethod
    def _select_device(pref):
        if pref == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if pref == "auto" and torch.cuda.is_available():
            return torch.device("cuda")
        if pref == "cuda":
            log.warning("INFERENCE_DEVICE=cuda requested but CUDA is unavailable; using CPU.")
        return torch.device("cpu")

    # -------------------------------------------------------------- helpers
    def path(self, slug) -> Path:
        return Path(self.config["MODEL_PATHS"][slug])

    def is_available(self, slug) -> bool:
        if slug == "vit":
            return bool(self.config.get("VIT_MODEL_ID"))
        return self.path(slug).is_file()

    def availability(self):
        return {slug: self.is_available(slug) for slug in MODEL_CLASSES}

    # -------------------------------------------------------------- loading
    def get(self, slug) -> LoadedModel:
        if slug not in MODEL_CLASSES:
            raise ModelNotAvailableError(f"Unknown algorithm '{slug}'.")
        if slug == "vit":
            if not self.config.get("VIT_MODEL_ID"):
                raise ModelNotAvailableError("The pretrained expression model is disabled in this environment.")
            cached = self._cache.get(slug)
            if cached:
                return cached
            with self._lock:
                cached = self._cache.get(slug)
                if cached:
                    return cached
                self._cache[slug] = self._load_pretrained()
                return self._cache[slug]
        path = self.path(slug)
        if not path.is_file():
            raise ModelNotAvailableError(
                f"The trained model file '{path.name}' was not found at '{path}'. Train the model with "
                f"train_models.py (or the notebook) and copy the checkpoint into the saved_models folder, "
                f"or set the model path in your environment variables.")
        mtime = path.stat().st_mtime
        cached = self._cache.get(slug)
        if cached and cached.mtime == mtime:
            return cached
        with self._lock:
            cached = self._cache.get(slug)
            if cached and cached.mtime == mtime:
                return cached
            self._cache[slug] = self._load(slug, path, mtime)
            return self._cache[slug]

    def _load(self, slug, path: Path, mtime: float) -> LoadedModel:
        try:
            ckpt = read_checkpoint(path, self.config.get("ALLOW_UNSAFE_CHECKPOINT_FALLBACK", True))
            state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            class_names = list(ckpt.get("class_names", self.default_classes)) if isinstance(ckpt, dict) \
                else list(self.default_classes)
            if len(class_names) != len(self.default_classes):
                raise ModelNotAvailableError(
                    f"'{path.name}' was trained with {len(class_names)} classes but the application "
                    f"expects {len(self.default_classes)} emotion classes.")
            if class_names != self.default_classes:
                log.warning("Class order in %s (%s) differs from config; using the checkpoint's order.",
                            path.name, class_names)
            model = MODEL_CLASSES[slug](num_classes=len(class_names))
            model.load_state_dict(state)  # strict: fails loudly on architecture mismatch
            model.to(self.device).eval()
            meta = {k: ckpt[k] for k in ("best_epoch", "best_val_loss") if isinstance(ckpt, dict) and k in ckpt}
            with torch.inference_mode():  # warm-up so the first timed call is representative
                self._forward(slug, model, torch.zeros(1, 1, 48, 48, device=self.device))
            log.info("Loaded %s from %s on %s", slug, path, self.device)
            return LoadedModel(model, class_names, mtime, meta)
        except ModelNotAvailableError:
            raise
        except Exception as exc:
            log.exception("Failed to load checkpoint %s", path)
            raise ModelNotAvailableError(
                f"The model file '{path.name}' could not be loaded ({type(exc).__name__}: {exc}). "
                f"It may be corrupted or was trained with a different architecture.") from exc

    def _load_pretrained(self) -> LoadedModel:
        try:
            model_id = self.config["VIT_MODEL_ID"]
            model = PretrainedExpressionModel(model_id, self.default_classes, self.device)
            return LoadedModel(model, self.default_classes, 0.0, {"model_id": model_id})
        except Exception as exc:
            log.exception("Failed to load pretrained expression model")
            raise ModelNotAvailableError(
                f"The pretrained expression model could not be loaded ({type(exc).__name__}: {exc}).") from exc

    # ------------------------------------------------------------ inference
    @staticmethod
    def _forward(slug, model, x):
        if slug == "dann":
            logits, _ = model(x, alpha=0.0, return_features=True)
        elif slug == "cncl-ir":
            logits, _ = model(x, return_features=True)
        else:
            logits = model(x)
        return logits

    def predict(self, slug, tensor: torch.Tensor) -> dict:
        """Run one preprocessed 1x1x48x48 tensor through the real trained model."""
        loaded = self.get(slug)
        if slug == "vit":
            return loaded.model.predict(tensor)
        x = tensor.to(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            logits = self._forward(slug, loaded.model, x)
            probs = torch.softmax(logits, dim=1)[0]
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        probs = probs.float().cpu().tolist()
        top = max(range(len(probs)), key=probs.__getitem__)
        return {
            "predicted_emotion": loaded.class_names[top],
            "confidence": probs[top] * 100.0,
            "probabilities": {c: p * 100.0 for c, p in zip(loaded.class_names, probs)},
            "processing_time": elapsed,
        }

    def info(self, slug) -> dict:
        if slug == "vit":
            model_id = self.config.get("VIT_MODEL_ID")
            return {"available": bool(model_id), "model_id": model_id,
                    "file_name": "Hugging Face pretrained model"}
        path = self.path(slug)
        data = {"available": path.is_file(), "path": str(path), "file_name": path.name}
        if path.is_file():
            st = path.stat()
            data["size_mb"] = round(st.st_size / 1048576, 2)
            data["last_modified"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
            cached = self._cache.get(slug)
            if cached:
                data.update(cached.checkpoint_meta)
        else:
            data["message"] = f"Model file not found: {path.name}"
        return data
