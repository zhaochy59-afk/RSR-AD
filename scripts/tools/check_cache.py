#!/usr/bin/env python3
from __future__ import annotations

import argparse
import numpy as np

from rsr.config import load_config
from rsr.data import build_dataset, classnames
from rsr.utils.cache import cache_identity, find_exact_cache, load_class_cache


def main():
    p = argparse.ArgumentParser(description="Verify all expected RSR caches without running CLIP.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset-config", required=True)
    p.add_argument("--cache-dir", default="results/cache_rsr_base")
    args = p.parse_args()
    cfg = load_config(args.config, args.dataset_config)
    name, root = cfg["dataset"]["name"], cfg["dataset"]["root"]
    for classname in classnames(name):
        ds = build_dataset(name, root, classname, cfg["model"]["scales"], cfg["evaluation"]["eval_size"])
        ident = cache_identity(cfg, name, ds, classname)
        cp = find_exact_cache(args.cache_dir, ident)
        data = load_class_cache(cp, expected_identity=ident)
        if not np.array_equal(data["ids"], np.arange(len(ds))):
            raise RuntimeError(f"{classname}: bad IDs")
        print(f"OK {classname:15s} {cp.name}")


if __name__ == "__main__": main()
