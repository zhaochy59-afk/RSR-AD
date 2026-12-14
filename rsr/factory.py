from __future__ import annotations

from .models import GEMCLIPBackbone
from .anomaly import (
    SelfReferenceScorer,
    CrossScaleReliability,
    CrossDepthReliabilityFusion,
    ReliableSelfReferenceDetector,
)
from .scoring import ImageLevelScorer


def build_detector(cfg: dict, device: str):
    m = cfg["model"]
    sr = cfg["self_reference"]
    cs = cfg["cross_scale"]
    cd = cfg["cross_depth"]

    backbone = GEMCLIPBackbone(
        model_name=m["name"],
        pretrained=m["pretrained"],
        layers=(m["shallow_layer"], m["deep_layer"]),
        patch_size=m["patch_size"],
        device=device,
    )
    self_ref = SelfReferenceScorer(
        patch_size=m["patch_size"],
        rho=sr["rho"],
        legacy_ref_grid=sr["legacy_ref_grid"],
        spatial_enabled_scales=sr["spatial_enabled_scales"],
        spatial_sigma=sr["spatial_sigma"],
        spatial_floor=sr["spatial_floor"],
        reference_mode=sr.get("reference_mode", "original"),
        exclusion_layer=sr.get("exclusion_layer", 9),
        exclusion_scale=sr.get("exclusion_scale", 448),
        exclusion_radius=sr.get("exclusion_radius", 0.05),
    )
    cross_scale = CrossScaleReliability(
        scales=m["scales"],
        target_grid=cs["target_grid"],
        radius=cs["radius"],
        gate_lambda=cs["gate_lambda"],
    )
    cross_depth = CrossDepthReliabilityFusion(
        tau_shallow=cd["tau_shallow"],
        tau_deep=cd["tau_deep"],
        shallow_power=cd["shallow_power"],
        deep_power=cd["deep_power"],
        deep_radius=cd["deep_radius"],
        residual_quantile=cd["residual_quantile"],
        beta=cd["beta"],
    )
    detector = ReliableSelfReferenceDetector(
        backbone=backbone,
        self_reference=self_ref,
        cross_scale=cross_scale,
        cross_depth=cross_depth,
        shallow_layer=m["shallow_layer"],
        deep_layer=m["deep_layer"],
    )
    return detector


def build_downstream_modules(cfg: dict):
    cs = cfg["cross_scale"]
    cd = cfg["cross_depth"]
    m = cfg["model"]
    ev = cfg["evaluation"]
    im = cfg["image_score"]
    cross_scale = CrossScaleReliability(
        scales=m["scales"], target_grid=cs["target_grid"], radius=cs["radius"], gate_lambda=cs["gate_lambda"]
    )
    cross_depth = CrossDepthReliabilityFusion(
        tau_shallow=cd["tau_shallow"], tau_deep=cd["tau_deep"],
        shallow_power=cd["shallow_power"], deep_power=cd["deep_power"],
        deep_radius=cd["deep_radius"], residual_quantile=cd["residual_quantile"], beta=cd["beta"],
    )
    scorer = ImageLevelScorer(
        scales=m["scales"], vision_multiplier=ev["vision_multiplier"], eval_size=ev["eval_size"],
        topk_percent=im["topk_percent"], cls_weight=im["cls_weight"],
    )
    return cross_scale, cross_depth, scorer
