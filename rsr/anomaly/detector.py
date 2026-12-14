from __future__ import annotations

import numpy as np

from .cross_scale import CrossScaleReliability, resize_maps
from .cross_depth import CrossDepthReliabilityFusion
from .self_reference import SelfReferenceScorer


class ReliableSelfReferenceDetector:
    """Final visual localization pipeline.

    This class deliberately contains no dataset logic, metrics, plotting, prompt
    code, or ablation policies. It is the clean deployable pixel-localization model.
    """

    def __init__(
        self,
        backbone,
        self_reference: SelfReferenceScorer,
        cross_scale: CrossScaleReliability,
        cross_depth: CrossDepthReliabilityFusion,
        shallow_layer: int = 3,
        deep_layer: int = 9,
    ) -> None:
        self.backbone = backbone
        self.self_reference = self_reference
        self.cross_scale = cross_scale
        self.cross_depth = cross_depth
        self.shallow_layer = int(shallow_layer)
        self.deep_layer = int(deep_layer)

    def extract_base(self, multiscale_images: dict[int, object]) -> dict:
        """Heavy CLIP/GEM step; suitable for explicit cache generation."""
        out = self.backbone.extract(multiscale_images)
        layer_maps: dict[int, dict[int, np.ndarray]] = {
            self.shallow_layer: {},
            self.deep_layer: {},
        }

        for layer in (self.shallow_layer, self.deep_layer):
            for size, tokens in out.patch_tokens[layer].items():
                scores = self.self_reference.score(tokens, size=size, layer=layer)
                spec = self.self_reference.scale_spec(size)
                native = scores.reshape(len(scores), spec.h, spec.h)
                layer_maps[layer][size] = resize_maps(native, self.cross_scale.target_grid)

        return {"layer_maps": layer_maps, "clip_cls": out.clip_cls}

    def finish_from_base(self, layer_maps: dict[int, dict[int, np.ndarray]], return_diagnostics=False):
        A3, d3 = self.cross_scale.fuse(
            layer_maps[self.shallow_layer], return_diagnostics=True
        )
        A9, d9 = self.cross_scale.fuse(
            layer_maps[self.deep_layer], return_diagnostics=True
        )
        final, dd = self.cross_depth.fuse(A3, A9, return_diagnostics=True)
        if not return_diagnostics:
            return final
        return final, {"A3": A3, "A9": A9, "cross_scale_L3": d3, "cross_scale_L9": d9, **dd}

    def infer(self, multiscale_images: dict[int, object], return_diagnostics=False):
        base = self.extract_base(multiscale_images)
        result = self.finish_from_base(base["layer_maps"], return_diagnostics=return_diagnostics)
        return result, base["clip_cls"]
