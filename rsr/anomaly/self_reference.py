from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F

from .spatial_reliability import spatial_reference_weights

EPS = 1e-8


@dataclass(frozen=True)
class ScaleSpec:
    size: int
    h: int
    n: int
    fixed_k: int
    search_width: int


class SelfReferenceScorer:
    """Single-query self-KNN anomaly scoring.

    Modes:
      original        - existing Self-KNN; original spatial weighting on 448/896.
      fixed           - legacy fixed exclusion on ONE configured (layer, scale).
      fixed_weighted  - legacy fixed exclusion + spatial weighting on ONE branch.
      fixed_all       - FINAL: spatial exclusion without weighting at L3/L9,
                        scales 448/896; the two 240 branches stay original.

    The legacy original search width is preserved (tie behavior at 448 px).
    """

    def __init__(
        self,
        patch_size: int = 16,
        rho: float = 0.009,
        legacy_ref_grid=(5, 10, 15, 20, 24, 28, 32, 40, 50, 64),
        spatial_enabled_scales=(448, 896),
        spatial_sigma: float = 0.05,
        spatial_floor: float = 0.25,
        reference_mode: str = "original",
        exclusion_layer: int = 9,
        exclusion_scale: int = 448,
        exclusion_radius: float = 0.05,
    ) -> None:
        self.patch_size = int(patch_size)
        self.rho = float(rho)
        self.legacy_ref_grid = tuple(int(x) for x in legacy_ref_grid)
        self.spatial_enabled_scales = set(int(x) for x in spatial_enabled_scales)
        self.spatial_sigma = float(spatial_sigma)
        self.spatial_floor = float(spatial_floor)
        if reference_mode not in {"original", "fixed", "fixed_weighted", "fixed_all"}:
            raise ValueError(f"Unsupported reference_mode={reference_mode}")
        if not (0.0 < exclusion_radius < 1.0):
            raise ValueError("exclusion_radius must be within (0,1)")
        self.reference_mode = reference_mode
        self.exclusion_layer = int(exclusion_layer)
        self.exclusion_scale = int(exclusion_scale)
        self.exclusion_radius = float(exclusion_radius)

    def scale_spec(self, size: int) -> ScaleSpec:
        size = int(size)
        h = size // self.patch_size
        n = h * h
        support_original = max(1, round(0.01 * n))
        base = max(1, round(self.rho * n))
        grid = sorted(
            {max(1, min(n - 1, round(k * n / 3136))) for k in self.legacy_ref_grid}
            | {base}
        )
        s_neighbors = 9 if size == 448 else support_original
        l_neighbors = support_original
        early_neighbors = max(2, round(5 * n / 3136))
        hub_neighbors = max(1, round(10 * n / 3136))

        fixed_k = max(1, min(n - 1, round(self.rho * n)))
        count = max(
            max(grid), s_neighbors, l_neighbors, early_neighbors, hub_neighbors, fixed_k, 2
        )
        if size == 448:
            count = max(count, 31)
        search_width = min(count, n - 1)
        return ScaleSpec(size=size, h=h, n=n, fixed_k=fixed_k, search_width=search_width)

    def expected_k(self, size: int) -> int:
        return self.scale_spec(size).fixed_k

    def _score_one(self, features: torch.Tensor, size: int, layer: int | None = None) -> np.ndarray:
        if features.ndim != 2:
            raise ValueError(f"Expected [N,D] features, got {tuple(features.shape)}")
        spec = self.scale_spec(size)
        if features.shape[0] != spec.n:
            raise ValueError(f"Scale {size}: expected {spec.n} patches, got {features.shape[0]}")

        x = F.normalize(features.float(), dim=-1, eps=1e-6)
        sim = x @ x.T
        sim.fill_diagonal_(-float("inf"))

        # FINAL All-Fixed: apply the exact single-branch Fixed rule to all four
        # dense branches. Keep the legacy single-branch modes for old ablations.
        if self.reference_mode == "fixed_all":
            use_exclusion = (layer in (3, 9) and int(size) in (448, 896))
        else:
            use_exclusion = (
                self.reference_mode != "original"
                and layer == self.exclusion_layer
                and int(size) == self.exclusion_scale
            )

        if use_exclusion:
            pos = torch.arange(spec.n, device=features.device)
            rc = torch.stack((pos // spec.h, pos % spec.h), dim=1).float()
            rc /= max(spec.h - 1, 1)
            spatial_distance = torch.cdist(rc, rc, p=2) / math.sqrt(2.0)
            excluded = spatial_distance < self.exclusion_radius
            candidate_sim = sim.masked_fill(excluded, -float("inf"))
            fixed_values, fixed_idx = torch.topk(
                candidate_sim, k=spec.fixed_k, dim=1, largest=True, sorted=True
            )
            if not bool(torch.isfinite(fixed_values).all()):
                raise RuntimeError("Spatial exclusion leaves fewer than K references")
            fixed_dist = 0.5 * (1.0 - fixed_values)
            if self.reference_mode in {"fixed", "fixed_all"}:
                score = fixed_dist.mean(dim=1)
            else:
                w = spatial_reference_weights(
                    fixed_idx, grid_h=spec.h,
                    sigma=self.spatial_sigma, floor=self.spatial_floor,
                )
                score = (w * fixed_dist).sum(dim=1) / w.sum(dim=1).clamp_min(EPS)
            return score.detach().cpu().numpy().astype(np.float32)

        values, idx = torch.topk(
            sim,
            k=spec.search_width,
            dim=1,
            largest=True,
            sorted=True,
        )
        dist = 0.5 * (1.0 - values)
        nb = idx[:, : spec.fixed_k]
        d = dist[:, : spec.fixed_k]

        if int(size) not in self.spatial_enabled_scales:
            score = d.mean(dim=1)
        else:
            w = spatial_reference_weights(
                nb,
                grid_h=spec.h,
                sigma=self.spatial_sigma,
                floor=self.spatial_floor,
            )
            score = (w * d).sum(dim=1) / w.sum(dim=1).clamp_min(EPS)
        return score.detach().cpu().numpy().astype(np.float32)

    def score(self, patch_features: torch.Tensor, size: int, layer: int | None = None) -> np.ndarray:
        """Score each image independently. Input [B,N,D], output [B,N]."""
        if patch_features.ndim != 3:
            raise ValueError(f"Expected [B,N,D], got {tuple(patch_features.shape)}")
        if self.reference_mode != "original" and layer is None:
            raise ValueError("layer is required for non-original reference_mode")
        return np.stack([self._score_one(x, size, layer) for x in patch_features], axis=0)
