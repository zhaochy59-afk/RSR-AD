from __future__ import annotations

from pathlib import Path

from .base import DatasetSplit
from .mvtec import MVTecDataset
from .visa import VisADataset


DATASETS = {
    "mvtec": MVTecDataset,
    "visa": VisADataset,
}


def classnames(dataset_name: str) -> list[str]:
    try:
        return list(DATASETS[dataset_name].CLASSNAMES)
    except KeyError as e:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Available: {list(DATASETS)}") from e


def build_dataset(
    dataset_name: str,
    root: str | Path,
    classname: str,
    scales=(240, 448, 896),
    eval_size=448,
):
    try:
        cls = DATASETS[dataset_name]
    except KeyError as e:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Available: {list(DATASETS)}") from e
    return cls(
        source=root,
        classname=classname,
        scales=scales,
        eval_size=eval_size,
        split=DatasetSplit.TEST,
    )
