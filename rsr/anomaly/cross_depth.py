from __future__ import annotations

import numpy as np

from .cross_scale import percentile_rank_map, local_max

EPS = 1e-8


def soft_rank_threshold(x: np.ndarray, tau: float, power: float = 1.0) -> np.ndarray:
    x = np.asarray(x, np.float32)
    y = np.clip((x - float(tau)) / max(1.0 - float(tau), EPS), 0.0, 1.0)
    if power != 1.0:
        y = np.power(y, float(power))
    return y.astype(np.float32)


class CrossDepthReliabilityFusion:
    """Final CDRF used in the paper.

    Historical CDPV used P3*V9. The final model intentionally uses the
    parameter-free arithmetic mean 0.5*(P3+V9).
    """

    def __init__(
        self,
        tau_shallow: float = 0.90,
        tau_deep: float = 0.60,
        shallow_power: float = 3.0,
        deep_power: float = 1.0,
        deep_radius: int = 1,
        residual_quantile: float = 95.0,
        beta: float = 0.25,
    ) -> None:
        self.tau_shallow = float(tau_shallow)
        self.tau_deep = float(tau_deep)
        self.shallow_power = float(shallow_power)
        self.deep_power = float(deep_power)
        self.deep_radius = int(deep_radius)
        self.residual_quantile = float(residual_quantile)
        self.beta = float(beta)

    def signals(self, A3: np.ndarray, A9: np.ndarray) -> dict[str, np.ndarray]:
        R3 = percentile_rank_map(A3)
        R9 = percentile_rank_map(A9)
        S9 = local_max(R9, self.deep_radius)
        P3 = soft_rank_threshold(R3, self.tau_shallow, self.shallow_power)
        V9 = soft_rank_threshold(S9, self.tau_deep, self.deep_power)
        W = (0.5 * (P3 + V9)).astype(np.float32)
        return {"R3": R3, "R9": R9, "S9": S9, "P3": P3, "V9": V9, "W": W}

    def fuse(self, A3: np.ndarray, A9: np.ndarray, return_diagnostics: bool = False):
        signals = self.signals(A3, A9)
        flat = np.asarray(A9, np.float32).reshape(len(A9), -1)
        scale = np.percentile(flat, self.residual_quantile, axis=1).astype(np.float32)
        scale = np.maximum(scale, EPS)[:, None, None]
        final = (
            np.asarray(A9, np.float32)
            + self.beta * scale * np.asarray(signals["W"], np.float32)
        ).astype(np.float32)
        if not return_diagnostics:
            return final
        diagnostics = dict(signals)
        diagnostics["residual_scale"] = scale
        return final, diagnostics


def fusion_ablation_maps(
    A3: np.ndarray,
    A9: np.ndarray,
    module: CrossDepthReliabilityFusion,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Paper ablation helper; not used by the final detector path."""
    s = module.signals(A3, A9)
    P3, V9 = s["P3"], s["V9"]
    weights = {
        "P3_ONLY": P3,
        "V9_ONLY": V9,
        "FUSE_AND": (P3 * V9).astype(np.float32),
        "FUSE_AVG": (0.5 * (P3 + V9)).astype(np.float32),
        "FUSE_OR": np.clip(P3 + V9 - P3 * V9, 0.0, 1.0).astype(np.float32),
        "FUSE_MAX": np.maximum(P3, V9).astype(np.float32),
    }
    flat = np.asarray(A9, np.float32).reshape(len(A9), -1)
    q = np.percentile(flat, module.residual_quantile, axis=1).astype(np.float32)
    q = np.maximum(q, EPS)[:, None, None]
    maps = {
        name: (np.asarray(A9, np.float32) + module.beta * q * w).astype(np.float32)
        for name, w in weights.items()
    }
    return maps, weights
