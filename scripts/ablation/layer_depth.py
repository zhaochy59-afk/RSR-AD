#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rsr.config import load_config, resolved_device
from rsr.data import build_dataset, classnames
from rsr.models import GEMCLIPBackbone, AveragePromptClassifier
from rsr.anomaly import SelfReferenceScorer, CrossScaleReliability, resize_maps
from rsr.scoring import ImageLevelScorer, topk_mean
from rsr.evaluation import ranking_metrics


def parse_layers(arg: str) -> list[int]:
    if arg == "all":
        return list(range(1, 13))
    vals = sorted(set(int(x.strip()) for x in arg.split(",") if x.strip()))
    if not vals or min(vals) < 1:
        raise ValueError("Invalid --layers")
    return vals


def main():
    p = argparse.ArgumentParser(description="Online L1-L12 localization-depth study using the frozen downstream pipeline.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset-config", required=True)
    p.add_argument("--layers", default="all")
    p.add_argument("--classes", default="all")
    p.add_argument("--out", default="results/ablation_layer_depth")
    args = p.parse_args()

    cfg = load_config(args.config, args.dataset_config)
    name, root = cfg["dataset"]["name"], cfg["dataset"]["root"]
    layers = parse_layers(args.layers)
    selected = classnames(name) if args.classes == "all" else [x.strip() for x in args.classes.split(",") if x.strip()]
    if not set(selected) <= set(classnames(name)):
        raise ValueError(f"Unknown class in {selected}")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = resolved_device(cfg)

    m, sr, cs_cfg = cfg["model"], cfg["self_reference"], cfg["cross_scale"]
    backbone = GEMCLIPBackbone(m["name"], m["pretrained"], layers=layers, patch_size=m["patch_size"], device=device)
    self_ref = SelfReferenceScorer(
        patch_size=m["patch_size"], rho=sr["rho"], legacy_ref_grid=sr["legacy_ref_grid"],
        spatial_enabled_scales=sr["spatial_enabled_scales"], spatial_sigma=sr["spatial_sigma"], spatial_floor=sr["spatial_floor"],
    )
    cross_scale = CrossScaleReliability(m["scales"], cs_cfg["target_grid"], cs_cfg["radius"], cs_cfg["gate_lambda"])
    scorer = ImageLevelScorer(
        m["scales"], cfg["evaluation"]["vision_multiplier"], cfg["evaluation"]["eval_size"],
        cfg["image_score"]["topk_percent"], cfg["image_score"]["cls_weight"],
    )

    rows = []
    try:
        for classname in selected:
            ds = build_dataset(name, root, classname, m["scales"], cfg["evaluation"]["eval_size"])
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))
            text = AveragePromptClassifier.from_prompt_json(
                backbone.gem_model, cfg["text"]["prompt_path"], classname.replace("_", " "), cfg["text"]["temperature"]
            )
            layer_maps = {l: {s: [] for s in m["scales"]} for l in layers}
            cls_lists = {s: [] for s in m["scales"]}

            for batch in tqdm(loader, desc=classname):
                out_b = backbone.extract(batch["image"])
                for s in m["scales"]:
                    cls_lists[s].append(float(text.anomaly_probability(out_b.clip_cls[s])[0]))
                for l in layers:
                    for s in m["scales"]:
                        scores = self_ref.score(out_b.patch_tokens[l][s], size=s)
                        spec = self_ref.scale_spec(s)
                        native = scores.reshape(1, spec.h, spec.h)
                        layer_maps[l][s].append(resize_maps(native, cs_cfg["target_grid"])[0])

            labels = np.asarray([ds.get_label(i) for i in range(len(ds))], np.int64)
            masks = np.asarray([ds.get_eval_mask(i) for i in range(len(ds))], np.uint8)
            cls_by_scale = {s: np.asarray(cls_lists[s], np.float32) for s in m["scales"]}
            cls_mean = scorer.mean_cls(cls_by_scale)

            for l in layers:
                maps = {s: np.asarray(layer_maps[l][s], np.float32) for s in m["scales"]}
                fused = cross_scale.fuse(maps)
                pred = scorer.pixel_map_for_eval(fused)
                p_auc, p_ap = ranking_metrics(masks, pred)
                top = topk_mean(pred, ratio=cfg["image_score"]["topk_percent"] / 100.0)
                combined = cfg["image_score"]["cls_weight"] * cls_mean + (1 - cfg["image_score"]["cls_weight"]) * top
                top_auc, top_ap = ranking_metrics(labels, top)
                img_auc, img_ap = ranking_metrics(labels, combined)
                rows.append({
                    "object_name": classname, "layer": f"L{l}",
                    "pixel_AUROC": p_auc, "pixel_AP": p_ap,
                    "image_AUROC_topk": top_auc, "image_AP_topk": top_ap,
                    "image_AUROC_cls_topk": img_auc, "image_AP_cls_topk": img_ap,
                })
            print(f"{classname}: done")
    finally:
        backbone.close()

    df = pd.DataFrame(rows); df.to_csv(out / "class_metrics.csv", index=False)
    macro = df.groupby("layer")[[c for c in df.columns if c not in {"object_name", "layer"}]].mean()
    # Sort numerically, not lexicographically.
    macro = macro.loc[sorted(macro.index, key=lambda x: int(x[1:]))]
    macro.to_csv(out / "macro_metrics.csv")
    print(macro.to_string())


if __name__ == "__main__":
    main()
