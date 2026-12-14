from __future__ import annotations

from pathlib import Path
import json
import math

import numpy as np
import torch


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=axis, keepdims=True)


class AveragePromptClassifier:
    """The only text classifier retained from FADE.

    The old code supported LR/MLP/KNN/RF/XGBoost/GMM prompt classifiers. None
    of them are part of the final paper model, so they are intentionally removed.
    This class reproduces the original `AverageTextModel`: mean normal prompt
    embedding vs mean abnormal prompt embedding, followed by temperature-scaled
    softmax.
    """

    def __init__(self, class_prototypes: np.ndarray, temperature: float = 100.0):
        if class_prototypes.shape[0] != 2:
            raise ValueError("Expected [normal, abnormal] prototypes")
        self.prototypes = np.asarray(class_prototypes, np.float32)
        self.temperature = float(temperature)

    @classmethod
    @torch.no_grad()
    def from_prompt_json(
        cls,
        gem_model,
        prompt_path: str | Path,
        classname: str,
        temperature: float = 100.0,
        batch_size: int = 64,
    ) -> "AveragePromptClassifier":
        prompt_path = Path(prompt_path)
        if not prompt_path.is_file():
            raise FileNotFoundError(prompt_path)
        with prompt_path.open("r", encoding="utf-8") as f:
            prompts = json.load(f)

        normal = [p.format(classname=classname) for p in prompts["normal"]["prompts"]]
        abnormal = [p.format(classname=classname) for p in prompts["abnormal"]["prompts"]]

        def encode(texts: list[str]) -> np.ndarray:
            chunks = []
            for i in range(math.ceil(len(texts) / batch_size)):
                out = gem_model.encode_text(texts[i * batch_size : (i + 1) * batch_size])
                arr = out.squeeze(0).detach().cpu().numpy()
                chunks.append(arr)
            return np.concatenate(chunks, axis=0).astype(np.float32)

        normal_emb = encode(normal)
        abnormal_emb = encode(abnormal)
        prototypes = np.stack([normal_emb.mean(0), abnormal_emb.mean(0)], axis=0)
        return cls(prototypes, temperature=temperature)

    def predict_proba(self, clip_cls_embeddings: np.ndarray) -> np.ndarray:
        x = np.asarray(clip_cls_embeddings, np.float32)
        logits = self.temperature * (x @ self.prototypes.T)
        return _softmax(logits, axis=1).astype(np.float32)

    def anomaly_probability(self, clip_cls_embeddings: np.ndarray) -> np.ndarray:
        return self.predict_proba(clip_cls_embeddings)[:, 1]
