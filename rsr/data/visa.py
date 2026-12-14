from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import PIL.Image

from .base import BaseAnomalyDataset, DatasetSplit, SampleRecord


class VisADataset(BaseAnomalyDataset):
    CLASSNAMES = [
        "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
        "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
    ]

    def _build_records(self) -> list[SampleRecord]:
        if self.split != DatasetSplit.TEST:
            raise ValueError("The final RSR project only uses the official VisA TEST split.")
        csv_path = self.source / "split_csv" / "1cls.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Official VisA split file not found: {csv_path}. "
                "The final paper protocol intentionally does not fall back to direct-folder evaluation."
            )

        table = pd.read_csv(csv_path)
        grouped: dict[str, list[SampleRecord]] = defaultdict(list)
        for _, row in table.iterrows():
            classname, split_name, label, image_path, mask_path = row.iloc[:5]
            if classname != self.classname or split_name != "test":
                continue
            anomaly = "good" if str(label) == "normal" else "anomaly"
            img = self.source / str(image_path)
            mask = None
            if anomaly != "good" and not pd.isna(mask_path) and str(mask_path):
                mask = self.source / str(mask_path)
            grouped[anomaly].append(
                SampleRecord(classname=self.classname, anomaly=anomaly, image_path=img, mask_path=mask)
            )

        records: list[SampleRecord] = []
        # Match the previous FADE ordering: sorted anomaly keys, then CSV order within each key.
        for anomaly in sorted(grouped):
            records.extend(grouped[anomaly])
        return records

    def _load_eval_mask(self, record: SampleRecord) -> np.ndarray:
        """Tiny-anomaly-preserving VisA GT protocol used in the frozen cross-dataset test."""
        if record.mask_path is None:
            return np.zeros((self.eval_size, self.eval_size), dtype=np.uint8)
        arr = np.asarray(PIL.Image.open(record.mask_path))
        if arr.ndim == 3:
            arr = np.any(arr != 0, axis=2).astype(np.float32)
        else:
            arr = (arr != 0).astype(np.float32)

        h, w = arr.shape[:2]
        if h == self.eval_size and w == self.eval_size:
            return arr.astype(np.uint8)
        if self.eval_size <= h and self.eval_size <= w:
            resized = cv2.resize(
                arr, (self.eval_size, self.eval_size), interpolation=cv2.INTER_AREA
            )
            return (resized > 0.0).astype(np.uint8)
        resized = cv2.resize(
            arr, (self.eval_size, self.eval_size), interpolation=cv2.INTER_NEAREST
        )
        return (resized > 0.5).astype(np.uint8)
