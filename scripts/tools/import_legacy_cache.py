#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from rsr.config import load_config
from rsr.data import build_dataset, classnames
from rsr.utils.cache import cache_identity, cache_path, save_class_cache

REQUIRED_LAYER = {"ids", "L3_240", "L3_448", "L3_896", "L9_240", "L9_448", "L9_896"}
REQUIRED_CLS = {"ids", "CLS_240", "CLS_448", "CLS_896"}
REQUIRED_COMBINED = REQUIRED_LAYER | {"CLS_240", "CLS_448", "CLS_896"}


def newest_matching(folder: str | Path, classname: str, required: set[str]) -> Path:
    matches = []
    for p in Path(folder).glob(f"{classname}_*.npz"):
        try:
            with np.load(p, allow_pickle=False) as z:
                if required.issubset(set(z.files)):
                    matches.append(p)
        except Exception:
            pass
    if not matches:
        raise FileNotFoundError(f"No compatible legacy cache for {classname} in {folder}")
    return max(matches, key=lambda p: p.stat().st_mtime_ns)


def main():
    p = argparse.ArgumentParser(
        description=(
            "Convert already-computed validated legacy caches into the clean RSR cache layout. "
            "NO CLIP inference is performed."
        )
    )
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset-config", required=True)
    p.add_argument("--out-cache-dir", default="results/cache_rsr_base")
    p.add_argument("--classes", default="all")
    p.add_argument("--legacy-layer-dir", help="MVTec: results/cache_fade_layer_depth_study")
    p.add_argument("--legacy-cls-dir", help="MVTec: results/cache_fade_cls_to_vision")
    p.add_argument("--legacy-combined-dir", help="VisA: results/cache_visa_cdpv_fixed")
    p.add_argument(
        "--confirm-frozen-cache",
        action="store_true",
        help="Required guard: confirm these caches came from the validated frozen L3/L9 + spatial pipeline.",
    )
    args = p.parse_args()
    if not args.confirm_frozen_cache:
        p.error("Pass --confirm-frozen-cache after verifying the legacy cache source.")

    cfg = load_config(args.config, args.dataset_config)
    name, root = cfg["dataset"]["name"], cfg["dataset"]["root"]
    selected = classnames(name) if args.classes == "all" else [x.strip() for x in args.classes.split(",") if x.strip()]
    out_dir = Path(args.out_cache_dir); out_dir.mkdir(parents=True, exist_ok=True)

    for classname in selected:
        ds = build_dataset(name, root, classname, cfg["model"]["scales"], cfg["evaluation"]["eval_size"])
        identity = cache_identity(cfg, name, ds, classname)

        if name == "mvtec":
            if not args.legacy_layer_dir or not args.legacy_cls_dir:
                p.error("MVTec conversion requires --legacy-layer-dir and --legacy-cls-dir")
            lp = newest_matching(args.legacy_layer_dir, classname, REQUIRED_LAYER)
            cp = newest_matching(args.legacy_cls_dir, classname, REQUIRED_CLS)
            with np.load(lp, allow_pickle=False) as lz, np.load(cp, allow_pickle=False) as cz:
                ids_l, ids_c = lz["ids"].astype(int), cz["ids"].astype(int)
                if not np.array_equal(ids_l, ids_c):
                    raise RuntimeError(f"{classname}: legacy layer/CLS IDs differ")
                layer_maps = {
                    3: {s: lz[f"L3_{s}"].copy() for s in (240, 448, 896)},
                    9: {s: lz[f"L9_{s}"].copy() for s in (240, 448, 896)},
                }
                cls_scores = {s: cz[f"CLS_{s}"].copy() for s in (240, 448, 896)}
                ids = ids_l
            print(f"{classname}: import layer={lp.name} cls={cp.name}")
        else:
            if not args.legacy_combined_dir:
                p.error("VisA conversion requires --legacy-combined-dir")
            cp = newest_matching(args.legacy_combined_dir, classname, REQUIRED_COMBINED)
            with np.load(cp, allow_pickle=False) as z:
                ids = z["ids"].astype(int) if "ids" in z.files else np.arange(len(ds), dtype=int)
                layer_maps = {
                    3: {s: z[f"L3_{s}"].copy() for s in (240, 448, 896)},
                    9: {s: z[f"L9_{s}"].copy() for s in (240, 448, 896)},
                }
                cls_scores = {s: z[f"CLS_{s}"].copy() for s in (240, 448, 896)}
            print(f"{classname}: import combined={cp.name}")

        expected = np.arange(len(ds), dtype=int)
        if not np.array_equal(ids, expected):
            raise RuntimeError(
                f"{classname}: legacy cache order/count does not match the current dataset loader. "
                "Do not coerce it; fix the protocol first."
            )
        out_path = cache_path(out_dir, identity)
        save_class_cache(out_path, identity, ids, layer_maps, cls_scores)
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
