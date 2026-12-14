from __future__ import annotations

import cv2
import numpy as np


def resize_float_maps(maps: np.ndarray, size: int) -> np.ndarray:
    maps = np.asarray(maps, np.float32)
    return np.asarray([cv2.resize(x, (size, size)) for x in maps], np.float32)


def resize_uint8_standard(maps: np.ndarray, size: int) -> np.ndarray:
    x = (np.clip(np.asarray(maps, np.float32), 0.0, 1.0) * 255).astype(np.uint8)
    return np.asarray([cv2.resize(m, (size, size)) for m in x], np.float32) / 255.0


def topk_mean(maps: np.ndarray, ratio: float = 0.01) -> np.ndarray:
    x = np.asarray(maps, np.float32).reshape(len(maps), -1)
    k = max(1, int(np.ceil(float(ratio) * x.shape[1])))
    kth = x.shape[1] - k
    return np.partition(x, kth, axis=1)[:, kth:].mean(axis=1)


class ImageLevelScorer:
    def __init__(
        self,
        scales=(240, 448, 896),
        vision_multiplier: float = 3.5,
        eval_size: int = 448,
        topk_percent: float = 1.0,
        cls_weight: float = 0.5,
    ) -> None:
        self.scales = tuple(int(x) for x in scales)
        self.vision_multiplier = float(vision_multiplier)
        self.eval_size = int(eval_size)
        self.topk_percent = float(topk_percent)
        self.cls_weight = float(cls_weight)

    def pixel_map_for_eval(self, map56: np.ndarray) -> np.ndarray:
        native = self.vision_multiplier * np.asarray(map56, np.float32)
        return resize_float_maps(native, self.eval_size)

    def mean_cls(self, cls_scores_by_scale: dict[int, np.ndarray]) -> np.ndarray:
        cls = np.mean(
            np.stack([np.asarray(cls_scores_by_scale[s], np.float64) for s in self.scales], axis=0),
            axis=0,
        )
        return np.clip(cls, 0.0, 1.0)

    def image_score(self, pixel_map_448: np.ndarray, cls_scores_by_scale: dict[int, np.ndarray]):
        cls = self.mean_cls(cls_scores_by_scale)
        top = topk_mean(pixel_map_448, ratio=self.topk_percent / 100.0)
        combined = self.cls_weight * cls + (1.0 - self.cls_weight) * top
        return combined.astype(np.float64), cls.astype(np.float64), top.astype(np.float64)
