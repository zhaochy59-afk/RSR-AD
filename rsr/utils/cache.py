from __future__ import annotations

from pathlib import Path
import hashlib
import json
import numpy as np

CACHE_REVISION = "rsr_base_cache_v1"


def dataset_signature(dataset) -> str:
    """Hash ordered sample identities so stale/reordered caches fail loudly."""
    rows = []
    for i in range(len(dataset)):
        r = dataset.get_record(i)
        rows.append(
            {
                "i": i,
                "image": str(r.image_path.resolve()),
                "mask": None if r.mask_path is None else str(r.mask_path.resolve()),
                "anomaly": r.anomaly,
            }
        )
    blob = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def cache_identity(cfg: dict, dataset_name: str, dataset, classname: str) -> dict:
    identity = {
        "revision": CACHE_REVISION,
        "dataset": dataset_name,
        "classname": classname,
        "dataset_signature": dataset_signature(dataset),
        "model_name": cfg["model"]["name"],
        "pretrained": str(cfg["model"]["pretrained"]),
        "scales": list(cfg["model"]["scales"]),
        "shallow_layer": int(cfg["model"]["shallow_layer"]),
        "deep_layer": int(cfg["model"]["deep_layer"]),
        "rho": float(cfg["self_reference"]["rho"]),
        "spatial_enabled_scales": list(cfg["self_reference"]["spatial_enabled_scales"]),
        "spatial_sigma": float(cfg["self_reference"]["spatial_sigma"]),
        "spatial_floor": float(cfg["self_reference"]["spatial_floor"]),
        "prompt_path": str(cfg["text"]["prompt_path"]),
        "text_model_type": str(cfg["text"]["model_type"]),
    }
    sr = cfg["self_reference"]
    mode = sr.get("reference_mode", "original")
    if mode == "fixed_all":
        # New official cache identity: distinct from ORIGINAL and single-branch
        # Fixed. The legacy exclusion_layer/scale keys are irrelevant here.
        identity.update({
            "reference_mode": mode,
            "exclusion_layers": [3, 9],
            "exclusion_scales": [448, 896],
            "exclusion_radius": float(sr.get("exclusion_radius", 0.05)),
        })
    elif mode != "original":
        # Preserve legacy cache identities byte-for-byte for past ablations.
        identity.update({
            "reference_mode": mode,
            "exclusion_layer": int(sr.get("exclusion_layer", 9)),
            "exclusion_scale": int(sr.get("exclusion_scale", 448)),
            "exclusion_radius": float(sr.get("exclusion_radius", 0.05)),
        })
    return identity


def identity_digest(identity: dict) -> str:
    blob = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def cache_path(cache_dir: str | Path, identity: dict) -> Path:
    cache_dir = Path(cache_dir)
    return cache_dir / f"{identity['classname']}_{identity_digest(identity)}.npz"


def save_class_cache(
    path: str | Path,
    identity: dict,
    ids: np.ndarray,
    layer_maps: dict[int, dict[int, np.ndarray]],
    cls_scores: dict[int, np.ndarray],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    shallow = int(identity["shallow_layer"])
    deep = int(identity["deep_layer"])
    arrays = {
        "ids": np.asarray(ids, dtype=np.int64),
        "identity_json": np.asarray(json.dumps(identity, sort_keys=True)),
    }
    for layer in (shallow, deep):
        for scale in identity["scales"]:
            arrays[f"L{layer}_{scale}"] = np.asarray(layer_maps[layer][int(scale)], np.float32)
    for scale in identity["scales"]:
        arrays[f"CLS_{scale}"] = np.asarray(cls_scores[int(scale)], np.float32)
    np.savez_compressed(path, **arrays)


def load_class_cache(path: str | Path, expected_identity: dict | None = None) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        identity = json.loads(str(z["identity_json"].item())) if "identity_json" in files else None
        if expected_identity is not None:
            if identity is None:
                raise RuntimeError(f"{path} has no new-project identity metadata")
            if identity != expected_identity:
                raise RuntimeError(
                    f"Cache identity mismatch for {path.name}. Refusing silent recomputation or stale-cache use."
                )
        if identity is None:
            raise RuntimeError(f"{path} is not an RSR cache. Use scripts/tools/import_legacy_cache.py first.")
        shallow = int(identity["shallow_layer"])
        deep = int(identity["deep_layer"])
        scales = tuple(int(s) for s in identity["scales"])
        required = {"ids"} | {f"L{l}_{s}" for l in (shallow, deep) for s in scales} | {f"CLS_{s}" for s in scales}
        missing = required - files
        if missing:
            raise RuntimeError(f"{path}: missing cache arrays {sorted(missing)}")
        return {
            "path": path,
            "identity": identity,
            "ids": z["ids"].astype(int),
            "layer_maps": {
                shallow: {s: z[f"L{shallow}_{s}"].copy() for s in scales},
                deep: {s: z[f"L{deep}_{s}"].copy() for s in scales},
            },
            "cls_scores": {s: z[f"CLS_{s}"].copy() for s in scales},
        }


def find_exact_cache(cache_dir: str | Path, identity: dict) -> Path:
    path = cache_path(cache_dir, identity)
    if not path.is_file():
        raise FileNotFoundError(
            f"Required cache does not exist: {path}\n"
            "This evaluator is CACHE-ONLY and will never initialize CLIP automatically. "
            "Run scripts/cache_features.py explicitly if you really want to compute it."
        )
    return path
