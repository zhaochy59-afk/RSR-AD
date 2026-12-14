#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rsr.config import load_config, resolved_device
from rsr.data import build_dataset, classnames
from rsr.factory import build_detector
from rsr.models import AveragePromptClassifier
from rsr.utils.cache import cache_identity, cache_path, save_class_cache


def parse_classes(arg: str, dataset_name: str) -> list[str]:
    known = classnames(dataset_name)
    if arg == "all":
        return known
    values = [x.strip() for x in arg.split(",") if x.strip()]
    if not values or not set(values) <= set(known):
        raise ValueError(f"Invalid classes. Available: {known}")
    return values


def main():
    p = argparse.ArgumentParser(
        description="Explicitly run the heavy CLIP/GEM stage and build frozen RSR base caches."
    )
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset-config", required=True)
    p.add_argument("--cache-dir", default="results/cache_rsr_base")
    p.add_argument("--classes", default="all")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config, args.dataset_config)
    dataset_name = cfg["dataset"]["name"]
    root = cfg["dataset"]["root"]
    device = resolved_device(cfg)
    selected = parse_classes(args.classes, dataset_name)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("RSR BASE-CACHE GENERATION (EXPLICIT GPU/CLIP RUN)")
    print("=" * 90)
    print(f"dataset={dataset_name} root={root}")
    print(f"device={device} classes={selected}")

    detector = build_detector(cfg, device=device)
    expected_k = {s: detector.self_reference.expected_k(s) for s in cfg["model"]["scales"]}
    if expected_k != {240: 2, 448: 7, 896: 28}:
        raise RuntimeError(f"Frozen K changed unexpectedly: {expected_k}")

    try:
        for classname in selected:
            ds = build_dataset(
                dataset_name,
                root,
                classname,
                scales=cfg["model"]["scales"],
                eval_size=cfg["evaluation"]["eval_size"],
            )
            identity = cache_identity(cfg, dataset_name, ds, classname)
            out_path = cache_path(cache_dir, identity)
            if out_path.exists() and not args.overwrite:
                raise FileExistsError(
                    f"Cache already exists: {out_path}\n"
                    "Refusing to overwrite. Pass --overwrite only if an explicit rerun is intended."
                )

            text_model = AveragePromptClassifier.from_prompt_json(
                detector.backbone.gem_model,
                cfg["text"]["prompt_path"],
                classname=classname.replace("_", " "),
                temperature=cfg["text"]["temperature"],
            )

            loader = DataLoader(
                ds,
                batch_size=1,
                shuffle=False,
                num_workers=int(cfg["runtime"].get("num_workers", 0)),
                pin_memory=(device == "cuda"),
            )
            shallow = int(cfg["model"]["shallow_layer"])
            deep = int(cfg["model"]["deep_layer"])
            layer_lists = {
                shallow: {s: [] for s in cfg["model"]["scales"]},
                deep: {s: [] for s in cfg["model"]["scales"]},
            }
            cls_lists = {s: [] for s in cfg["model"]["scales"]}

            for batch in tqdm(loader, desc=classname):
                base = detector.extract_base(batch["image"])
                for layer in (shallow, deep):
                    for s in cfg["model"]["scales"]:
                        layer_lists[layer][s].append(base["layer_maps"][layer][s][0])
                for s in cfg["model"]["scales"]:
                    cls_prob = text_model.anomaly_probability(base["clip_cls"][s])
                    cls_lists[s].append(float(cls_prob[0]))

            layer_maps = {
                layer: {s: np.asarray(layer_lists[layer][s], np.float32) for s in cfg["model"]["scales"]}
                for layer in (shallow, deep)
            }
            cls_scores = {s: np.asarray(cls_lists[s], np.float32) for s in cfg["model"]["scales"]}
            ids = np.arange(len(ds), dtype=np.int64)
            save_class_cache(out_path, identity, ids, layer_maps, cls_scores)
            print(f"{classname}: saved {out_path}")
    finally:
        detector.backbone.close()


if __name__ == "__main__":
    main()
