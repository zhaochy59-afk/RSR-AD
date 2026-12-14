from __future__ import annotations

from pathlib import Path
import cv2
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_anomaly_figure(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    anomaly_map: np.ndarray,
    save_path: str | Path,
    image_score: float | None = None,
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    amap = np.asarray(anomaly_map, np.float32)
    amin, amax = float(amap.min()), float(amap.max())
    norm = (amap - amin) / max(amax - amin, 1e-8)
    heat = cv2.cvtColor(cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(heat, 0.5, image_rgb.astype(np.uint8), 0.5, 0)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    axes[0].imshow(image_rgb); axes[0].set_title("Image")
    axes[1].imshow(mask, cmap="gray"); axes[1].set_title("GT")
    axes[2].imshow(norm, cmap="jet", vmin=0, vmax=1); axes[2].set_title("Anomaly map")
    title = "Overlay" if image_score is None else f"Overlay\nscore={image_score:.4f}"
    axes[3].imshow(overlay); axes[3].set_title(title)
    for ax in axes: ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
