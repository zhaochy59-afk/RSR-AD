from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import PIL.Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# OpenCLIP preprocessing used by the original FADE code.
OPENCLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
OPENCLIP_STD = [0.26862954, 0.26130258, 0.27577711]


class DatasetSplit(Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


@dataclass(frozen=True)
class SampleRecord:
    classname: str
    anomaly: str
    image_path: Path
    mask_path: Path | None

    @property
    def is_anomaly(self) -> int:
        return int(self.anomaly != "good")


class BaseAnomalyDataset(Dataset):
    """Test-oriented dataset base for the final RSR model.

    The original FADE dataset class included augmentation and train/few-shot
    utilities. They are intentionally removed because the final method is
    training-free and uses no normal support set.
    """

    CLASSNAMES: list[str] = []

    def __init__(
        self,
        source: str | Path,
        classname: str,
        scales: Iterable[int] = (240, 448, 896),
        eval_size: int = 448,
        split: DatasetSplit = DatasetSplit.TEST,
    ) -> None:
        super().__init__()
        self.source = Path(source)
        self.classname = classname
        self.scales = tuple(int(s) for s in scales)
        self.eval_size = int(eval_size)
        self.split = split
        if not self.source.is_dir():
            raise FileNotFoundError(self.source)
        if classname not in self.CLASSNAMES:
            raise ValueError(f"Unknown class '{classname}'. Available: {self.CLASSNAMES}")

        self.image_transforms = {
            s: transforms.Compose(
                [
                    transforms.Resize((s, s), interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=OPENCLIP_MEAN, std=OPENCLIP_STD),
                ]
            )
            for s in self.scales
        }
        self.records = self._build_records()

    def _build_records(self) -> list[SampleRecord]:
        raise NotImplementedError

    def _load_eval_mask(self, record: SampleRecord) -> np.ndarray:
        """Default MVTec-compatible mask resize: bilinear -> threshold > .5."""
        if record.mask_path is None:
            return np.zeros((self.eval_size, self.eval_size), dtype=np.uint8)
        arr = np.asarray(PIL.Image.open(record.mask_path))
        if arr.ndim == 3:
            arr = np.any(arr != 0, axis=2).astype(np.float32)
        else:
            arr = (arr != 0).astype(np.float32)
        arr = cv2.resize(arr, (self.eval_size, self.eval_size), interpolation=cv2.INTER_LINEAR)
        return (arr > 0.5).astype(np.uint8)

    def get_record(self, idx: int) -> SampleRecord:
        return self.records[idx]

    def get_label(self, idx: int) -> int:
        return self.records[idx].is_anomaly

    def get_eval_mask(self, idx: int) -> np.ndarray:
        return self._load_eval_mask(self.records[idx])

    def get_eval_metadata(self, idx: int) -> dict:
        r = self.records[idx]
        return {
            "index": idx,
            "classname": r.classname,
            "anomaly": r.anomaly,
            "is_anomaly": r.is_anomaly,
            "image_path": str(r.image_path),
            "mask_path": None if r.mask_path is None else str(r.mask_path),
        }

    def __getitem__(self, idx: int) -> dict:
        record = self.records[idx]
        image = PIL.Image.open(record.image_path).convert("RGB")
        original_w, original_h = image.size
        multiscale = {s: tfm(image) for s, tfm in self.image_transforms.items()}
        return {
            "image": multiscale,
            "mask": torch.from_numpy(self._load_eval_mask(record)).unsqueeze(0).float(),
            "classname": record.classname,
            "anomaly": record.anomaly,
            "is_anomaly": record.is_anomaly,
            "image_name": str(record.image_path.relative_to(self.source).with_suffix("")),
            "image_path": str(record.image_path),
            "mask_path": "None" if record.mask_path is None else str(record.mask_path),
            "original_img_height": original_h,
            "original_img_width": original_w,
        }

    def __len__(self) -> int:
        return len(self.records)
