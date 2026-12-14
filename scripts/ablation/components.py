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
from rsr.anomaly import SelfReferenceScorer, CrossScaleReliability, CrossDepthReliabilityFusion, resize_maps
from rsr.scoring import ImageLevelScorer, topk_mean
from rsr.evaluation import ranking_metrics


def main():
    p = argparse.ArgumentParser(description="Online incremental ablation for the paper's reliability chain.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset-config", required=True)
    p.add_argument("--classes", default="all")
    p.add_argument("--out", default="results/ablation_components")
    args = p.parse_args()

    cfg = load_config(args.config, args.dataset_config)
    name, root = cfg["dataset"]["name"], cfg["dataset"]["root"]
    selected = classnames(name) if args.classes == "all" else [x.strip() for x in args.classes.split(",") if x.strip()]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = resolved_device(cfg)
    m, sr, cs_cfg, cd_cfg = cfg["model"], cfg["self_reference"], cfg["cross_scale"], cfg["cross_depth"]

    # L12 is included only as the pre-depth-selection reference representation.
    backbone = GEMCLIPBackbone(m["name"], m["pretrained"], layers=(3, 9, 12), patch_size=m["patch_size"], device=device)
    vanilla = SelfReferenceScorer(
        patch_size=m["patch_size"], rho=sr["rho"], legacy_ref_grid=sr["legacy_ref_grid"],
        spatial_enabled_scales=(), spatial_sigma=sr["spatial_sigma"], spatial_floor=sr["spatial_floor"],
    )
    spatial = SelfReferenceScorer(
        patch_size=m["patch_size"], rho=sr["rho"], legacy_ref_grid=sr["legacy_ref_grid"],
        spatial_enabled_scales=sr["spatial_enabled_scales"], spatial_sigma=sr["spatial_sigma"], spatial_floor=sr["spatial_floor"],
    )
    equal_scale = CrossScaleReliability(m["scales"], cs_cfg["target_grid"], radius=0, gate_lambda=0.0)
    reliable_scale = CrossScaleReliability(m["scales"], cs_cfg["target_grid"], cs_cfg["radius"], cs_cfg["gate_lambda"])
    cdrf = CrossDepthReliabilityFusion(
        cd_cfg["tau_shallow"], cd_cfg["tau_deep"], cd_cfg["shallow_power"], cd_cfg["deep_power"],
        cd_cfg["deep_radius"], cd_cfg["residual_quantile"], cd_cfg["beta"],
    )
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
            # variant -> layer -> scale list
            base = {
                "L12_VANILLA": {12: {s: [] for s in m["scales"]}},
                "L12_SPATIAL": {12: {s: [] for s in m["scales"]}},
                "L9_SPATIAL": {9: {s: [] for s in m["scales"]}},
                "L3_SPATIAL": {3: {s: [] for s in m["scales"]}},
            }
            cls_lists = {s: [] for s in m["scales"]}

            for batch in tqdm(loader, desc=classname):
                bo = backbone.extract(batch["image"])
                for s in m["scales"]:
                    cls_lists[s].append(float(text.anomaly_probability(bo.clip_cls[s])[0]))
                    spec = spatial.scale_spec(s)
                    # L12 vanilla and spatial
                    sc = vanilla.score(bo.patch_tokens[12][s], s).reshape(1, spec.h, spec.h)
                    base["L12_VANILLA"][12][s].append(resize_maps(sc, cs_cfg["target_grid"])[0])
                    sc = spatial.score(bo.patch_tokens[12][s], s).reshape(1, spec.h, spec.h)
                    base["L12_SPATIAL"][12][s].append(resize_maps(sc, cs_cfg["target_grid"])[0])
                    for l, key in ((9, "L9_SPATIAL"), (3, "L3_SPATIAL")):
                        sc = spatial.score(bo.patch_tokens[l][s], s).reshape(1, spec.h, spec.h)
                        base[key][l][s].append(resize_maps(sc, cs_cfg["target_grid"])[0])

            labels = np.asarray([ds.get_label(i) for i in range(len(ds))], np.int64)
            masks = np.asarray([ds.get_eval_mask(i) for i in range(len(ds))], np.uint8)
            cls_by_scale = {s: np.asarray(cls_lists[s], np.float32) for s in m["scales"]}
            cls_mean = scorer.mean_cls(cls_by_scale)

            l12_v = {s: np.asarray(base["L12_VANILLA"][12][s]) for s in m["scales"]}
            l12_s = {s: np.asarray(base["L12_SPATIAL"][12][s]) for s in m["scales"]}
            l9_s = {s: np.asarray(base["L9_SPATIAL"][9][s]) for s in m["scales"]}
            l3_s = {s: np.asarray(base["L3_SPATIAL"][3][s]) for s in m["scales"]}

            maps = {
                "1_L12_SELF_KNN": equal_scale.fuse(l12_v),
                "2_PLUS_SPATIAL": equal_scale.fuse(l12_s),
                "3_PLUS_CROSS_SCALE": reliable_scale.fuse(l12_s),
                "4_PLUS_DEPTH_SELECTION_L9": reliable_scale.fuse(l9_s),
            }
            A3 = reliable_scale.fuse(l3_s); A9 = maps["4_PLUS_DEPTH_SELECTION_L9"]
            maps["5_PLUS_CDRF_FINAL"] = cdrf.fuse(A3, A9)

            for policy, raw in maps.items():
                pred = scorer.pixel_map_for_eval(raw)
                p_auc, p_ap = ranking_metrics(masks, pred)
                top = topk_mean(pred, ratio=cfg["image_score"]["topk_percent"] / 100.0)
                image_score = cfg["image_score"]["cls_weight"] * cls_mean + (1 - cfg["image_score"]["cls_weight"]) * top
                i_auc, i_ap = ranking_metrics(labels, image_score)
                rows.append({"object_name": classname, "policy": policy, "pixel_AUROC": p_auc, "pixel_AP": p_ap, "image_AUROC": i_auc, "image_AP": i_ap})
            print(f"{classname}: done")
    finally:
        backbone.close()

    df = pd.DataFrame(rows); df.to_csv(out / "class_metrics.csv", index=False)
    macro = df.groupby("policy")[["pixel_AUROC", "pixel_AP", "image_AUROC", "image_AP"]].mean()
    macro = macro.loc[sorted(macro.index)]
    macro.to_csv(out / "macro_metrics.csv")
    print(macro.to_string())


if __name__ == "__main__":
    main()
