from __future__ import annotations

from pathlib import Path

from .base import BaseAnomalyDataset, DatasetSplit, SampleRecord


class MVTecDataset(BaseAnomalyDataset):
    CLASSNAMES = [
        "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
        "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
    ]

    def _build_records(self) -> list[SampleRecord]:
        if self.split != DatasetSplit.TEST:
            raise ValueError("The final RSR project only uses the MVTec TEST split.")

        class_dir = self.source / self.classname / "test"
        gt_dir = self.source / self.classname / "ground_truth"
        if not class_dir.is_dir():
            raise FileNotFoundError(class_dir)

        records: list[SampleRecord] = []
        for anomaly_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            anomaly = anomaly_dir.name
            images = sorted(p for p in anomaly_dir.iterdir() if p.is_file())
            masks = []
            if anomaly != "good":
                mask_dir = gt_dir / anomaly
                masks = sorted(p for p in mask_dir.iterdir() if p.is_file())
                if len(masks) != len(images):
                    raise RuntimeError(
                        f"{self.classname}/{anomaly}: {len(images)} images but {len(masks)} masks"
                    )
            for i, image_path in enumerate(images):
                records.append(
                    SampleRecord(
                        classname=self.classname,
                        anomaly=anomaly,
                        image_path=image_path,
                        mask_path=None if anomaly == "good" else masks[i],
                    )
                )
        return records
