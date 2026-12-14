from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import hashlib
import json
import yaml


def _deep_update(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def load_config(default_path: str | Path, dataset_path: str | Path | None = None) -> dict:
    default_path = Path(default_path)
    if not default_path.is_file():
        raise FileNotFoundError(default_path)
    with default_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if dataset_path is not None:
        dataset_path = Path(dataset_path)
        if not dataset_path.is_file():
            raise FileNotFoundError(dataset_path)
        with dataset_path.open("r", encoding="utf-8") as f:
            cfg = _deep_update(cfg, yaml.safe_load(f) or {})

    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    scales = tuple(int(x) for x in cfg["model"]["scales"])
    if scales != (240, 448, 896):
        raise ValueError(f"The validated paper configuration expects scales (240,448,896), got {scales}")
    if int(cfg["model"]["patch_size"]) != 16:
        raise ValueError("The current validated model assumes patch size 16.")
    if int(cfg["model"]["shallow_layer"]) != 3 or int(cfg["model"]["deep_layer"]) != 9:
        raise ValueError("The current paper model is frozen to L3/L9.")
    if cfg["cross_depth"].get("fusion", "avg") != "avg":
        raise ValueError("The final paper model uses AVG CDRF, not AND/OR/MAX.")

    sr = cfg["self_reference"]
    mode = sr.get("reference_mode", "original")
    if mode not in {"original", "fixed", "fixed_weighted", "fixed_all"}:
        raise ValueError(f"Unknown self_reference.reference_mode={mode!r}")
    if mode == "fixed_all":
        # EXACT experimental scope: L3/L9 at 448/896, while 240 is unchanged.
        if set(int(s) for s in sr["spatial_enabled_scales"]) != {448, 896}:
            raise ValueError("fixed_all expects spatial_enabled_scales=[448,896]")
        radius = float(sr.get("exclusion_radius", 0.05))
        if not 0.0 < radius < 1.0:
            raise ValueError("fixed_all exclusion_radius must lie in (0,1)")


def model_fingerprint(cfg: dict) -> str:
    """Fingerprint only parameters that can change cached inference outputs."""
    relevant = {
        "model": cfg["model"],
        "self_reference": cfg["self_reference"],
        "text": cfg["text"],
    }
    blob = json.dumps(relevant, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def resolved_device(cfg: dict) -> str:
    import torch

    value = str(cfg.get("runtime", {}).get("device", "auto"))
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value not in {"cpu", "cuda"}:
        raise ValueError(f"Unknown runtime.device={value}")
    return value


def dump_config(cfg: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
