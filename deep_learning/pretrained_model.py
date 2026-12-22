"""Pretrained facial-expression classifier used as a reliable reference model."""
from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


class PretrainedExpressionModel:
    def __init__(self, model_id: str, class_names: list[str], device: torch.device):
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id).to(device).eval()
        self.class_names = class_names
        self.device = device
        self._teacher_indices = [self.model.config.label2id[name] for name in class_names]

    def predict(self, tensor: torch.Tensor) -> dict:
        gray = tensor.detach().cpu().squeeze(0).squeeze(0)
        gray = ((gray * 0.5 + 0.5).clamp(0, 1).numpy() * 255).astype(np.uint8)
        image = Image.fromarray(gray, mode="L").convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        start = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(pixel_values=pixel_values).logits
            probs = torch.softmax(logits, dim=1)[0, self._teacher_indices].float().cpu().tolist()
        elapsed = time.perf_counter() - start

        top = max(range(len(probs)), key=probs.__getitem__)
        return {
            "predicted_emotion": self.class_names[top],
            "confidence": probs[top] * 100.0,
            "probabilities": {name: prob * 100.0 for name, prob in zip(self.class_names, probs)},
            "processing_time": elapsed,
        }
