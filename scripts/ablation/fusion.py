#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from rsr.config import load_config
from rsr.data import build_dataset, classnames
from rsr.factory import build_downstream_modules
from rsr.anomaly.cross_depth import fusion_ablation_maps
from rsr.evaluation import ranking_metrics, evaluate_class
from rsr.scoring import topk_mean, resize_float_maps, resize_uint8_standard
from rsr.utils.cache import cache_identity, find_exact_cache, load_class_cache


def parse_classes(arg, dataset_name):
    known = classnames(dataset_name)
    if arg == "all": return known
    values = [x.strip() for x in arg.split(",") if x.strip()]
    if not set(values) <= set(known): raise ValueError(f"Available: {known}")
    return values


def main():
    p = argparse.ArgumentParser(description="CACHE-ONLY P3/V9 fusion ablation for MVTec or VisA.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset-config", required=True)
    p.add_argument("--cache-dir", default="results/cache_rsr_base")
    p.add_argument("--out", default="results/ablation_fusion")
    p.add_argument("--classes", default="all")
    args = p.parse_args()

    cfg = load_config(args.config, args.dataset_config)
    dataset_name, root = cfg["dataset"]["name"], cfg["dataset"]["root"]
    selected = parse_classes(args.classes, dataset_name)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cross_scale, cross_depth, scorer = build_downstream_modules(cfg)
    shallow, deep = int(cfg["model"]["shallow_layer"]), int(cfg["model"]["deep_layer"])

    rows, sig_rows = [], []
    for classname in selected:
        ds = build_dataset(dataset_name, root, classname, cfg["model"]["scales"], cfg["evaluation"]["eval_size"])
        identity = cache_identity(cfg, dataset_name, ds, classname)
        cache = load_class_cache(find_exact_cache(args.cache_dir, identity), expected_identity=identity)
        A3 = cross_scale.fuse(cache["layer_maps"][shallow])
        A9 = cross_scale.fuse(cache["layer_maps"][deep])
        maps, signals = fusion_ablation_maps(A3, A9, cross_depth)
        policies = {
            "L3_BASE": A3,
            "L9_BASE": A9,
            "RAW_AVG_50": (0.5 * (A3 + A9)).astype(np.float32),
            **maps,
        }

        labels = np.asarray([ds.get_label(i) for i in range(len(ds))], np.int64)
        masks = np.asarray([ds.get_eval_mask(i) for i in range(len(ds))], np.uint8)
        cls_mean = scorer.mean_cls(cache["cls_scores"])

        for policy, raw in policies.items():
            pred = scorer.pixel_map_for_eval(raw)
            top = topk_mean(pred, ratio=cfg["image_score"]["topk_percent"] / 100.0)
            image_score = cfg["image_score"]["cls_weight"] * cls_mean + (1 - cfg["image_score"]["cls_weight"]) * top
            m = evaluate_class(labels, masks, pred, image_score, cfg["evaluation"]["pro_max_fpr"])
            top_auc, top_ap = ranking_metrics(labels, top)
            rows.append({
                "object_name": classname,
                "policy": policy,
                **m,
                "image_AUROC_topk": top_auc,
                "image_AP_topk": top_ap,
            })

        gt = masks.astype(bool); bg = ~gt
        for name, signal in signals.items():
            signal448 = resize_float_maps(signal, cfg["evaluation"]["eval_size"])
            mgt = float(signal448[gt].mean()) if gt.any() else np.nan
            mbg = float(signal448[bg].mean()) if bg.any() else np.nan
            sig_rows.append({
                "object_name": classname, "signal": name,
                "mean_gt": mgt, "mean_bg": mbg,
                "gt_bg_ratio": mgt / max(mbg, 1e-12), "gt_bg_diff": mgt - mbg,
            })
        print(f"{classname}: done")

    df = pd.DataFrame(rows)
    df.to_csv(out / "class_metrics.csv", index=False)
    metric_cols = [c for c in df.columns if c not in {"object_name", "policy"}]
    macro = df.groupby("policy")[metric_cols].mean().sort_values("pixel_AUROC", ascending=False)
    macro.to_csv(out / "macro_metrics.csv")
    sig = pd.DataFrame(sig_rows)
    sig.to_csv(out / "signal_diagnostics.csv", index=False)
    sig.groupby("signal")[["mean_gt", "mean_bg", "gt_bg_ratio", "gt_bg_diff"]].mean().to_csv(out / "signal_macro.csv")
    print("\n", macro.to_string())


if __name__ == "__main__":
    main()
