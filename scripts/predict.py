#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
import PIL.Image
import torch
from torchvision import transforms

from rsr.config import load_config, resolved_device
from rsr.data.base import OPENCLIP_MEAN, OPENCLIP_STD
from rsr.factory import build_detector, build_downstream_modules
from rsr.models import AveragePromptClassifier
from rsr.visualization import save_anomaly_figure


def main():
    p = argparse.ArgumentParser(description="Online single-image RSR inference (explicit CLIP run).")
    p.add_argument("image")
    p.add_argument("--classname", required=True, help="Object class used only for the image-level CLIP prompt branch")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="results/predict")
    args = p.parse_args()

    cfg = load_config(args.config)
    device = resolved_device(cfg)
    detector = build_detector(cfg, device=device)
    _, _, scorer = build_downstream_modules(cfg)
    prompt_model = AveragePromptClassifier.from_prompt_json(
        detector.backbone.gem_model,
        cfg["text"]["prompt_path"],
        classname=args.classname.replace("_", " "),
        temperature=cfg["text"]["temperature"],
    )

    image_path = Path(args.image)
    image = PIL.Image.open(image_path).convert("RGB")
    multiscale = {}
    for s in cfg["model"]["scales"]:
        tfm = transforms.Compose([
            transforms.Resize((s, s), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(OPENCLIP_MEAN, OPENCLIP_STD),
        ])
        multiscale[s] = tfm(image).unsqueeze(0)

    try:
        final, cls_emb = detector.infer(multiscale, return_diagnostics=False)
    finally:
        detector.backbone.close()

    cls_scores = {s: prompt_model.anomaly_probability(cls_emb[s]) for s in cfg["model"]["scales"]}
    pred = scorer.pixel_map_for_eval(final)
    image_score, _, _ = scorer.image_score(pred, cls_scores)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "anomaly_map.npy", pred[0])
    rgb = np.asarray(image.resize((cfg["evaluation"]["eval_size"], cfg["evaluation"]["eval_size"])))
    save_anomaly_figure(rgb, np.zeros(pred[0].shape, np.uint8), pred[0], out / "prediction.png", float(image_score[0]))
    print(f"image anomaly score: {float(image_score[0]):.6f}")
    print(f"saved: {(out / 'prediction.png').resolve()}")


if __name__ == "__main__":
    main()
