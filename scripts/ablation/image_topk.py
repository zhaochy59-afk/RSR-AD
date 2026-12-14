#!/usr/bin/env python3
"""RSR-AD image-level Top-K percentage ablation; cache-only, never loads GEM/CLIP.

Run from the RSR-AD project root:
    PYTHONPATH=. python -u scripts/ablation/image_topk.py \
        --dataset-config configs/mvtec.yaml \
        --cache-dir results/cache_mvtec_fresh \
        --out results/ablation_image_topk_mvtec

This experiment changes only the Top-K percentage (not the original maps,
CLIP CLS scores, or CLS fusion weight). All metrics are per-class and macro
means across classes, matching scripts/evaluate.py's image-level evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rsr.config import load_config
from rsr.data import build_dataset, classnames
from rsr.evaluation import ranking_metrics
from rsr.factory import build_downstream_modules
from rsr.scoring import topk_mean
from rsr.utils.cache import cache_identity, find_exact_cache, load_class_cache


def parse_classes(raw: str, dataset: str) -> list[str]:
    available = classnames(dataset)
    if raw == "all":
        return available
    chosen = [name.strip() for name in raw.split(",") if name.strip()]
    if not chosen or not set(chosen).issubset(available):
        raise ValueError(f"Invalid --classes={raw!r}; available: {available}")
    return chosen


def parse_percentages(raw: str) -> list[float]:
    result: list[float] = []
    for item in raw.split(","):
        p = float(item.strip())
        if not (0.0 < p <= 100.0):
            raise ValueError(f"Top-K percentage must be in (0, 100], got {p}")
        if p not in result:
            result.append(p)
    if not result:
        raise ValueError("--percentages must not be empty")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="CACHE ONLY: image-level Top-K percentage ablation.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out", default="results/ablation_image_topk")
    parser.add_argument("--classes", default="all")
    parser.add_argument("--percentages", default="0.1,0.5,1,2,5,10,20")
    args = parser.parse_args()

    cfg = load_config(args.config, args.dataset_config)
    dataset_name, root = cfg["dataset"]["name"], cfg["dataset"]["root"]
    selected = parse_classes(args.classes, dataset_name)
    ratios = parse_percentages(args.percentages)
    cls_weight = float(cfg["image_score"]["cls_weight"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # This builds ONLY numpy-based downstream modules, not a GEM/CLIP backbone.
    cross_scale, cross_depth, scorer = build_downstream_modules(cfg)
    shallow = int(cfg["model"]["shallow_layer"])
    deep = int(cfg["model"]["deep_layer"])
    rows: list[dict] = []

    print("=" * 78)
    print("RSR IMAGE-LEVEL TOP-K ABLATION — CACHE ONLY; NO CLIP INFERENCE")
    print(f"dataset={dataset_name}  topk_percent={ratios}  cls_weight={cls_weight}")
    print("=" * 78)

    for name in selected:
        ds = build_dataset(dataset_name, root, name, cfg["model"]["scales"], cfg["evaluation"]["eval_size"])
        identity = cache_identity(cfg, dataset_name, ds, name)
        data = load_class_cache(find_exact_cache(args.cache_dir, identity), expected_identity=identity)
        if not np.array_equal(data["ids"], np.arange(len(ds), dtype=int)):
            raise RuntimeError(f"{name}: cache sample order disagrees with dataset")

        labels = np.asarray([ds.get_label(i) for i in range(len(ds))], np.int64)
        a_shallow = cross_scale.fuse(data["layer_maps"][shallow])
        a_deep = cross_scale.fuse(data["layer_maps"][deep])
        final = cross_depth.fuse(a_shallow, a_deep)
        pixels = scorer.pixel_map_for_eval(final)  # 3.5x then float resize to 448; matches evaluate.py
        cls = scorer.mean_cls(data["cls_scores"])
        cls_auc, cls_ap = ranking_metrics(labels, cls)

        for p in ratios:
            top = topk_mean(pixels, ratio=p / 100.0)  # percentages, NOT the count of pixels
            combined = cls_weight * cls + (1.0 - cls_weight) * top
            auc, ap = ranking_metrics(labels, combined)
            top_auc, top_ap = ranking_metrics(labels, top)

            # Guard that p=1 reproduces the official scorer exactly.
            if p == float(cfg["image_score"]["topk_percent"]):
                official, _, _ = scorer.image_score(pixels, data["cls_scores"])
                np.testing.assert_allclose(combined, official, rtol=0, atol=1e-12)

            rows.append({
                "object_name": name,
                "topk_percent": p,
                "cls_weight": cls_weight,
                "image_AUROC": auc,
                "image_AP": ap,
                "image_AUROC_topk_only": top_auc,
                "image_AP_topk_only": top_ap,
                "image_AUROC_cls_only": cls_auc,
                "image_AP_cls_only": cls_ap,
            })
        print(f"{name}: {len(ds)} images, {len(ratios)} Top-K settings processed", flush=True)

    detail = pd.DataFrame(rows)
    detail.to_csv(out / "class_metrics.csv", index=False, float_format="%.10f")
    cols = [
        "image_AUROC", "image_AP", "image_AUROC_topk_only", "image_AP_topk_only",
        "image_AUROC_cls_only", "image_AP_cls_only",
    ]
    macro = detail.groupby("topk_percent", sort=True)[cols].mean().reset_index()
    if 1.0 in ratios:
        baseline = float(macro.loc[macro["topk_percent"] == 1.0, "image_AUROC"].iloc[0])
        macro["delta_AUROC_vs_1pct"] = macro["image_AUROC"] - baseline
    macro.to_csv(out / "macro_metrics.csv", index=False, float_format="%.10f")
    (out / "experiment_config.json").write_text(
        json.dumps({"dataset_name": dataset_name, "classes": selected,
                    "percentages": ratios, "cls_weight": cls_weight,
                    "original_topk_percent": cfg["image_score"]["topk_percent"],
                    "cache_dir": args.cache_dir}, indent=2), encoding="utf-8"
    )

    print("\nMACRO (unweighted mean across classes)")
    print(macro.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"Saved: {out.resolve()}")


if __name__ == "__main__":
    main()
