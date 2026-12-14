#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from rsr.config import load_config
from rsr.data import build_dataset, classnames
from rsr.factory import build_downstream_modules
from rsr.evaluation import ranking_metrics
from rsr.utils.cache import cache_identity, find_exact_cache, load_class_cache

BUCKETS = [
    ("tiny", 0.0, 0.001),
    ("small", 0.001, 0.01),
    ("medium", 0.01, 0.05),
    ("large", 0.05, float("inf")),
]


def main():
    p = argparse.ArgumentParser(description="CACHE-ONLY final CDRF anomaly-size analysis.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset-config", required=True)
    p.add_argument("--cache-dir", default="results/cache_rsr_base")
    p.add_argument("--out", default="results/anomaly_size")
    args = p.parse_args()

    cfg = load_config(args.config, args.dataset_config)
    name, root = cfg["dataset"]["name"], cfg["dataset"]["root"]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cs, cd, scorer = build_downstream_modules(cfg)
    shallow, deep = cfg["model"]["shallow_layer"], cfg["model"]["deep_layer"]

    collected = {b[0]: {"masks": [], "L9": [], "FINAL": []} for b in BUCKETS}
    counts = {b[0]: 0 for b in BUCKETS}

    for classname in classnames(name):
        ds = build_dataset(name, root, classname, cfg["model"]["scales"], cfg["evaluation"]["eval_size"])
        ident = cache_identity(cfg, name, ds, classname)
        cache = load_class_cache(find_exact_cache(args.cache_dir, ident), expected_identity=ident)
        A3 = cs.fuse(cache["layer_maps"][shallow]); A9 = cs.fuse(cache["layer_maps"][deep])
        final = cd.fuse(A3, A9)
        l9_pred = scorer.pixel_map_for_eval(A9); final_pred = scorer.pixel_map_for_eval(final)

        for i in range(len(ds)):
            mask = ds.get_eval_mask(i)
            if mask.sum() == 0:
                continue
            ratio = float(mask.mean())
            for label, lo, hi in BUCKETS:
                if lo <= ratio < hi:
                    collected[label]["masks"].append(mask)
                    collected[label]["L9"].append(l9_pred[i])
                    collected[label]["FINAL"].append(final_pred[i])
                    counts[label] += 1
                    break

    rows = []
    for label, _, _ in BUCKETS:
        masks = np.asarray(collected[label]["masks"])
        for policy in ("L9", "FINAL"):
            preds = np.asarray(collected[label][policy])
            auc, ap = ranking_metrics(masks, preds) if len(masks) else (np.nan, np.nan)
            rows.append({"bucket": label, "policy": policy, "n": counts[label], "pixel_AUROC": auc, "pixel_AP": ap})
    df = pd.DataFrame(rows)
    df.to_csv(out / "size_metrics.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
