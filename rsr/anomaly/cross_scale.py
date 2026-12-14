from __future__ import annotations

import math
import cv2
import numpy as np
import torch
import torch.nn.functional as F

STD_MAX_3_UNIT = math.sqrt(2.0 / 9.0)


def resize_maps(maps: np.ndarray, size: int) -> np.ndarray:
    maps = np.asarray(maps, np.float32)
    return np.asarray([cv2.resize(x, (size, size)) for x in maps], np.float32)


def percentile_rank_map(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    b, h, w = x.shape
    n = h * w
    flat = x.reshape(b, n)
    order = np.argsort(flat, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.float32)
    base = np.arange(n, dtype=np.float32)
    if n > 1:
        base /= float(n - 1)
    rows = np.arange(b)[:, None]
    ranks[rows, order] = base[None, :]
    return ranks.reshape(b, h, w)


def local_max(x: np.ndarray, radius: int) -> np.ndarray:
    if radius == 0:
        return np.asarray(x, np.float32)
    t = torch.from_numpy(np.asarray(x, np.float32)).unsqueeze(1)
    t = F.pad(t, (radius, radius, radius, radius), mode="replicate")
    k = 2 * radius + 1
    return F.max_pool2d(t, kernel_size=k, stride=1, padding=0)[:, 0].numpy()


class CrossScaleReliability:
    def __init__(
        self,
        scales=(240, 448, 896),
        target_grid: int = 56,
        radius: int = 2,
        gate_lambda: float = 0.5,
    ) -> None:
        self.scales = tuple(int(x) for x in scales)
        self.target_grid = int(target_grid)
        self.radius = int(radius)
        self.gate_lambda = float(gate_lambda)
        if len(self.scales) != 3:
            raise ValueError("The validated consistency normalization assumes exactly three scales.")

    def align(self, maps_by_scale: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        out = {}
        for s in self.scales:
            if s not in maps_by_scale:
                raise KeyError(f"Missing scale {s}")
            x = np.asarray(maps_by_scale[s], np.float32)
            if x.shape[-2:] != (self.target_grid, self.target_grid):
                x = resize_maps(x, self.target_grid)
            out[s] = x
        return out

    def fuse(self, maps_by_scale: dict[int, np.ndarray], return_diagnostics: bool = False):
        aligned = self.align(maps_by_scale)
        v = np.stack([aligned[s] for s in self.scales], axis=1)  # [B,3,H,W]
        equal = np.mean(v, axis=1, dtype=np.float32)
        ranks = np.stack([percentile_rank_map(v[:, j]) for j in range(3)], axis=1)
        if self.radius > 0:
            ranks = np.stack(
                [local_max(ranks[:, j], self.radius) for j in range(3)], axis=1
            )
        rank_std = np.std(ranks, axis=1).astype(np.float32)
        consistency = np.clip(1.0 - rank_std / STD_MAX_3_UNIT, 0.0, 1.0).astype(np.float32)
        gate = ((1.0 - self.gate_lambda) + self.gate_lambda * consistency).astype(np.float32)
        fused = (equal * gate).astype(np.float32)
        if not return_diagnostics:
            return fused
        return fused, {
            "aligned": aligned,
            "equal": equal,
            "ranks": ranks,
            "consistency": consistency,
            "gate": gate,
        }
