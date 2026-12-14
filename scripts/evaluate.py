#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

from rsr.config import load_config
from rsr.data import build_dataset, classnames
from rsr.factory import build_downstream_modules
from rsr.evaluation import ranking_metrics, evaluate_class
from rsr.scoring import resize_uint8_standard, topk_mean
from rsr.utils.cache import cache_identity, find_exact_cache, load_class_cache


def parse_classes(arg: str, dataset_name: str) -> list[str]:
    known = classnames(dataset_name)
    if arg == "all": return known
    values = [x.strip() for x in arg.split(",") if x.strip()]
    if not values or not set(values) <= set(known):
        raise ValueError(f"Invalid classes. Available: {known}")
    return values


def mean_dict(rows: list[dict], keys: list[str]) -> dict:
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}


def main():
    p = argparse.ArgumentParser(description="CACHE-ONLY final RSR evaluation. Never initializes CLIP.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset-config", required=True)
    p.add_argument("--cache-dir", default="results/cache_rsr_base")
    p.add_argument("--out", default="results/eval_rsr")
    p.add_argument("--classes", default="all")
    args = p.parse_args()

    cfg = load_config(args.config, args.dataset_config)
    dataset_name, root = cfg["dataset"]["name"], cfg["dataset"]["root"]
    selected = parse_classes(args.classes, dataset_name)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cross_scale, cross_depth, scorer = build_downstream_modules(cfg)

    print("=" * 90)
    print("RSR FINAL EVALUATION — CACHE ONLY; CLIP INITIALIZATION IS DISABLED")
    print("=" * 90)

    rows, signal_rows = [], []
    for classname in selected:
        ds = build_dataset(dataset_name, root, classname, cfg["model"]["scales"], cfg["evaluation"]["eval_size"])
        identity = cache_identity(cfg, dataset_name, ds, classname)
        cp = find_exact_cache(args.cache_dir, identity)
        cache = load_class_cache(cp, expected_identity=identity)
        expected_ids = np.arange(len(ds), dtype=int)
        if not np.array_equal(cache["ids"], expected_ids):
            raise RuntimeError(f"{classname}: dataset/cache ordered IDs differ")

        shallow, deep = int(cfg["model"]["shallow_layer"]), int(cfg["model"]["deep_layer"])
        A3 = cross_scale.fuse(cache["layer_maps"][shallow])
        A9 = cross_scale.fuse(cache["layer_maps"][deep])
        final, diag = cross_depth.fuse(A3, A9, return_diagnostics=True)

        pred = scorer.pixel_map_for_eval(final)
        image_score, cls_score, top_score = scorer.image_score(pred, cache["cls_scores"])
        labels = np.asarray([ds.get_label(i) for i in range(len(ds))], np.int64)
        masks = np.asarray([ds.get_eval_mask(i) for i in range(len(ds))], np.uint8)

        metrics = evaluate_class(labels, masks, pred, image_score, cfg["evaluation"]["pro_max_fpr"])
        top_auc, top_ap = ranking_metrics(labels, top_score)
        cls_auc, cls_ap = ranking_metrics(labels, cls_score)

        native = cfg["evaluation"]["vision_multiplier"] * final
        repo_pred = resize_uint8_standard(native, cfg["evaluation"]["eval_size"])
        repo = evaluate_class(labels, masks, repo_pred, image_score, cfg["evaluation"]["pro_max_fpr"])

        row = {
            "object_name": classname,
            **metrics,
            "image_AUROC_topk": top_auc,
            "image_AP_topk": top_ap,
            "image_AUROC_cls_only": cls_auc,
            "image_AP_cls_only": cls_ap,
            "pixel_AUROC_uint8": repo["pixel_AUROC"],
            "PRO_uint8": repo["PRO"],
            "F1_uint8": repo["F1"],
            "anomaly_pixel_AUROC_uint8": repo["anomaly_pixel_AUROC"],
        }
        rows.append(row)

        gt = masks.astype(bool)
        bg = ~gt
        for name in ("P3", "V9", "W"):
            signal = np.asarray(diag[name], np.float32)
            signal448 = scorer.pixel_map_for_eval(signal / max(cfg["evaluation"]["vision_multiplier"], 1e-8))
            # The multiplier cancels for means/ratios, but resizing matches GT support.
            mgt = float(signal448[gt].mean()) if gt.any() else np.nan
            mbg = float(signal448[bg].mean()) if bg.any() else np.nan
            signal_rows.append({
                "object_name": classname,
                "signal": name,
                "mean_gt": mgt,
                "mean_bg": mbg,
                "gt_bg_ratio": mgt / max(mbg, 1e-12),
                "gt_bg_diff": mgt - mbg,
            })
        print(f"{classname}: Pixel AUROC={metrics['pixel_AUROC']:.6f} AP={metrics['pixel_AP']:.6f}")

    metric_keys = [k for k in rows[0] if k != "object_name"]
    macro = {"object_name": "macro", **mean_dict(rows, metric_keys)}
    df = pd.DataFrame(rows + [macro])
    df.to_csv(out / "class_metrics.csv", index=False)

    sig = pd.DataFrame(signal_rows)
    sig.to_csv(out / "signal_diagnostics.csv", index=False)
    sig_macro = sig.groupby("signal")[["mean_gt", "mean_bg", "gt_bg_ratio", "gt_bg_diff"]].mean()
    sig_macro.to_csv(out / "signal_diagnostics_macro.csv")

    (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    print("\nMACRO")
    print(pd.DataFrame([macro]).to_string(index=False))
    print(f"Saved: {out.resolve()}")


if __name__ == "__main__":
    main()
