from __future__ import annotations

from bisect import bisect
import numpy as np
from scipy.ndimage import label as connected_components
from sklearn import metrics as skmetrics


def ranking_metrics(mask, score):
    """Stable/tie-grouped binary AUROC and AP used by the final experiments."""
    y = np.asarray(mask).reshape(-1).astype(bool)
    s = np.asarray(score).reshape(-1).astype(np.float64)
    if y.size != s.size:
        raise ValueError(f"metric size mismatch: {y.size} vs {s.size}")
    if not np.isfinite(s).all():
        raise ValueError("non-finite score")
    pos = int(y.sum())
    neg = int(len(y) - pos)
    if pos == 0 or neg == 0:
        return np.nan, np.nan

    order = np.argsort(s, kind="stable")[::-1]
    sy = y[order]
    ss = s[order]
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    tp = np.cumsum(sy, dtype=np.int64)[ends].astype(float)
    fp = ends + 1 - tp
    recall = tp / pos
    fpr = fp / neg
    auc = float(
        np.sum(np.diff(np.r_[0.0, fpr]) * (np.r_[0.0, recall][:-1] + recall) / 2.0)
    )
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * tp / (ends + 1)))
    return auc, ap


def pixel_f1_max(anomaly_maps, masks) -> float:
    scores = np.asarray(anomaly_maps).reshape(-1)
    labels = np.asarray(masks).reshape(-1).astype(int)
    precision, recall, _ = skmetrics.precision_recall_curve(labels, scores)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    return float(np.max(f1))


def compute_pro(anomaly_maps, ground_truth_maps):
    anomaly_maps = np.asarray(anomaly_maps)
    ground_truth_maps = np.asarray(ground_truth_maps)
    if ground_truth_maps.ndim == 4:
        ground_truth_maps = ground_truth_maps[:, 0]

    structure = np.ones((3, 3), dtype=int)
    shape = (len(anomaly_maps), anomaly_maps[0].shape[0], anomaly_maps[0].shape[1])
    fp_changes = np.zeros(shape, dtype=np.uint32)
    pro_changes = np.zeros(shape, dtype=np.float64)
    num_ok_pixels = 0
    num_gt_regions = 0

    for gt_ind, gt_map in enumerate(ground_truth_maps):
        labeled, n_components = connected_components(gt_map, structure)
        num_gt_regions += n_components
        ok_mask = labeled == 0
        num_ok_pixels += int(np.sum(ok_mask))

        fp_change = np.zeros_like(gt_map, dtype=fp_changes.dtype)
        fp_change[ok_mask] = 1
        pro_change = np.zeros_like(gt_map, dtype=np.float64)
        for k in range(n_components):
            region_mask = labeled == (k + 1)
            region_size = np.sum(region_mask)
            if region_size:
                pro_change[region_mask] = 1.0 / region_size
        fp_changes[gt_ind] = fp_change
        pro_changes[gt_ind] = pro_change

    anomaly_scores_flat = np.asarray(anomaly_maps).ravel().copy()
    fp_flat = fp_changes.ravel()
    pro_flat = pro_changes.ravel()
    sort_idxs = np.argsort(anomaly_scores_flat).astype(np.uint32)[::-1]
    np.take(anomaly_scores_flat, sort_idxs, out=anomaly_scores_flat)
    np.take(fp_flat, sort_idxs, out=fp_flat)
    np.take(pro_flat, sort_idxs, out=pro_flat)

    np.cumsum(fp_flat, out=fp_flat)
    fp_flat = fp_flat.astype(np.float32, copy=False)
    if num_ok_pixels:
        fp_flat /= num_ok_pixels
    np.cumsum(pro_flat, out=pro_flat)
    if num_gt_regions:
        pro_flat /= num_gt_regions

    keep = np.append(np.diff(anomaly_scores_flat) != 0, True)
    fprs = np.clip(fp_flat[keep], None, 1.0)
    pros = np.clip(pro_flat[keep], None, 1.0)
    return np.r_[0.0, fprs, 1.0], np.r_[0.0, pros, 1.0]


def trapezoid(x, y, x_max=None):
    x = np.asarray(x)
    y = np.asarray(y)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    correction = 0.0
    if x_max is not None:
        if x_max not in x:
            ins = bisect(x, x_max)
            if not 0 < ins < len(x):
                raise ValueError("x_max must lie within the PRO curve range")
            y_interp = y[ins - 1] + (y[ins] - y[ins - 1]) * (x_max - x[ins - 1]) / (x[ins] - x[ins - 1])
            correction = 0.5 * (y_interp + y[ins - 1]) * (x_max - x[ins - 1])
        keep = x <= x_max
        x, y = x[keep], y[keep]
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])) + correction)


def aupro(anomaly_maps, masks, max_fpr: float = 0.30) -> float:
    fpr, pro = compute_pro(anomaly_maps, masks)
    area = trapezoid(fpr, pro, x_max=max_fpr)
    return area / float(max_fpr)


def evaluate_class(labels, masks, pixel_map, image_score, pro_max_fpr=0.30) -> dict:
    p_auc, p_ap = ranking_metrics(masks, pixel_map)
    i_auc, i_ap = ranking_metrics(labels, image_score)
    anomaly_idx = np.flatnonzero(np.asarray(masks).reshape(len(masks), -1).sum(axis=1) > 0)
    anomaly_auc = np.nan
    if len(anomaly_idx):
        anomaly_auc, _ = ranking_metrics(np.asarray(masks)[anomaly_idx], np.asarray(pixel_map)[anomaly_idx])
    return {
        "pixel_AUROC": p_auc,
        "pixel_AP": p_ap,
        "image_AUROC": i_auc,
        "image_AP": i_ap,
        "PRO": aupro(pixel_map, masks, max_fpr=pro_max_fpr),
        "F1": pixel_f1_max(pixel_map, masks),
        "anomaly_pixel_AUROC": anomaly_auc,
    }
