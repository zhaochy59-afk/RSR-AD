from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


class TransformerLayerCollector:
    """Capture intermediate ViT block outputs without modifying the GEM/CLIP backbone.

    This preserves the behavior used in the validated layer-depth and VisA scripts.
    Layer numbers are 1-based in the public interface.
    """

    def __init__(self, visual, layers_1based: Iterable[int]):
        self.layers_1based = sorted(set(int(x) for x in layers_1based))
        self.indices = [x - 1 for x in self.layers_1based]
        self.captured = {i: [] for i in self.indices}
        self.handles = []

        blocks = visual.transformer.resblocks
        n_blocks = len(blocks)
        for layer in self.layers_1based:
            if not 1 <= layer <= n_blocks:
                raise ValueError(f"Layer L{layer} invalid for a {n_blocks}-block transformer")
        for i in self.indices:
            self.handles.append(blocks[i].register_forward_hook(self._make_hook(i)))

    def _make_hook(self, index: int):
        def hook(module, inputs, output):
            out = output
            if isinstance(out, (tuple, list)):
                tensors = [item for item in out if hasattr(item, "ndim")]
                if not tensors:
                    return
                out = tensors[0]
            if not hasattr(out, "ndim") or out.ndim != 3:
                return
            self.captured[index].append(out.detach())
        return hook

    def clear(self) -> None:
        for key in self.captured:
            self.captured[key] = []

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def get_layer_patch_tokens(
        self,
        layer_1based: int,
        batch_size: int,
        expected_patches: int,
    ) -> torch.Tensor:
        idx = int(layer_1based) - 1
        candidates = self.captured[idx]
        chosen = None

        for t in reversed(candidates):
            if t.ndim != 3:
                continue
            # LND
            if t.shape[0] == expected_patches + 1 and t.shape[1] == batch_size:
                chosen = t.permute(1, 0, 2)
            # NLD
            elif t.shape[0] == batch_size and t.shape[1] == expected_patches + 1:
                chosen = t
            if chosen is not None:
                break

        if chosen is None:
            shapes = [tuple(x.shape) for x in candidates]
            raise RuntimeError(
                f"L{layer_1based}: cannot find state for B={batch_size}, "
                f"patches={expected_patches}; captured={shapes}"
            )
        return chosen[:, 1:, :].float()


@dataclass
class BackboneOutput:
    patch_tokens: dict[int, dict[int, torch.Tensor]]  # layer -> scale -> [B,N,D]
    clip_cls: dict[int, np.ndarray]                  # scale -> [B,D]


class GEMCLIPBackbone:
    """Thin wrapper around the existing `gem` package used by FADE.

    Keep the repository's `gem/` code and OpenCLIP checkpoint in place; this
    project intentionally does not duplicate or modify that dependency.
    """

    def __init__(
        self,
        model_name: str,
        pretrained: str,
        layers=(3, 9),
        patch_size: int = 16,
        device: str = "cuda",
    ) -> None:
        import gem

        self.device = device
        self.patch_size = int(patch_size)
        self.layers = tuple(int(x) for x in layers)
        self.gem_model = gem.create_gem_model(
            model_name=model_name,
            pretrained=pretrained,
            device=device,
        )
        self.visual = self.gem_model.model.visual
        self.collector = TransformerLayerCollector(self.visual, self.layers)

    def close(self) -> None:
        self.collector.close()

    @torch.no_grad()
    def extract(self, multiscale_images: dict[int, torch.Tensor]) -> BackboneOutput:
        patch_tokens = {layer: {} for layer in self.layers}
        clip_cls: dict[int, np.ndarray] = {}

        for size, images in multiscale_images.items():
            images = images.to(self.device)
            if images.ndim != 4:
                raise ValueError(f"Expected image tensor [B,3,H,W], got {tuple(images.shape)}")
            batch_size = images.shape[0]
            expected_patches = (int(size) // self.patch_size) ** 2

            self.collector.clear()
            _, features_clip = self.visual(images)
            features_clip = F.normalize(features_clip, dim=-1)
            clip_cls[int(size)] = features_clip[:, 0, :].detach().cpu().numpy()

            for layer in self.layers:
                patch_tokens[layer][int(size)] = self.collector.get_layer_patch_tokens(
                    layer,
                    batch_size=batch_size,
                    expected_patches=expected_patches,
                )

        return BackboneOutput(patch_tokens=patch_tokens, clip_cls=clip_cls)
