"""Registro y auditoría de modelos entrenados YOLO26s-seg (.pt) para Baches Perú AI."""
from __future__ import annotations

import hashlib
import json
import os
import pickletools
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_FILENAME = "models_registry.json"


def compute_file_sha256(path: Path) -> str:
    """Calcula el hash SHA-256 de un archivo de pesos."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_pt_checkpoint(pt_path: Path) -> Dict[str, Any]:
    """Extrae metadatos de entrenamiento desde un checkpoint .pt de Ultralytics sin ejecutar código."""
    pt_path = Path(pt_path)
    info: Dict[str, Any] = {
        "filename": pt_path.name,
        "path": str(pt_path),
        "size_bytes": pt_path.stat().st_size if pt_path.is_file() else 0,
        "size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2) if pt_path.is_file() else 0.0,
        "valid_archive": False,
        "architecture": "unknown",
        "task": "segment",
        "seed": None,
        "imgsz": 960,
        "epochs": None,
        "batch": None,
        "ultralytics_version": None,
        "trained_date": None,
        "val_metrics": {},
    }
    if not pt_path.is_file() or not zipfile.is_zipfile(pt_path):
        return info

    try:
        with zipfile.ZipFile(pt_path, "r") as z:
            pkl_candidates = [n for n in z.namelist() if n.endswith("data.pkl")]
            if not pkl_candidates:
                return info
            pkl_data = z.read(pkl_candidates[0])
            info["valid_archive"] = True

        ops = list(pickletools.genops(pkl_data))
        keys = {
            "date", "version", "epochs", "batch", "imgsz", "seed", "yaml_file",
            "project", "fitness", "task",
            "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)",
            "metrics/precision(M)", "metrics/recall(M)", "metrics/mAP50(M)", "metrics/mAP50-95(M)",
        }
        found: Dict[str, Any] = {}
        for i, (_, arg, _) in enumerate(ops):
            if isinstance(arg, str) and arg in keys and arg not in found:
                for j in range(i + 1, min(i + 5, len(ops))):
                    nop, narg, _ = ops[j]
                    if nop.name in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
                        continue
                    if nop.name in (
                        "SHORT_BINUNICODE", "BINUNICODE", "BINFLOAT",
                        "BININT", "BININT1", "BININT2", "INT", "FLOAT",
                        "NONE", "NEWTRUE", "NEWFALSE",
                    ):
                        found[arg] = narg
                    break

        info["architecture"] = str(found.get("yaml_file", "yolo26s-seg.yaml")).replace(".yaml", "")
        info["task"] = str(found.get("task", "segment"))
        info["seed"] = int(found["seed"]) if found.get("seed") is not None else None
        info["imgsz"] = int(found["imgsz"]) if found.get("imgsz") is not None else 960
        info["epochs"] = int(found["epochs"]) if found.get("epochs") is not None else None
        info["batch"] = int(found["batch"]) if found.get("batch") is not None else None
        info["ultralytics_version"] = str(found["version"]) if found.get("version") else None
        info["trained_date"] = str(found["date"]) if found.get("date") else None
        info["val_metrics"] = {
            "box_precision": round(float(found.get("metrics/precision(B)", 0.0)), 4),
            "box_recall": round(float(found.get("metrics/recall(B)", 0.0)), 4),
            "box_map50": round(float(found.get("metrics/mAP50(B)", 0.0)), 4),
            "box_map50_95": round(float(found.get("metrics/mAP50-95(B)", 0.0)), 4),
            "mask_precision": round(float(found.get("metrics/precision(M)", 0.0)), 4),
            "mask_recall": round(float(found.get("metrics/recall(M)", 0.0)), 4),
            "mask_map50": round(float(found.get("metrics/mAP50(M)", 0.0)), 4),
            "mask_map50_95": round(float(found.get("metrics/mAP50-95(M)", 0.0)), 4),
            "fitness": round(float(found.get("fitness", 0.0)), 5),
        }
    except Exception:
        pass
    return info


def discover_trained_models(models_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Descubre todos los pesos .pt disponibles en models/ y los enriquece con models_registry.json."""
    target_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
    if not target_dir.exists():
        return []

    registry_by_file: Dict[str, Dict[str, Any]] = {}
    reg_file = target_dir / REGISTRY_FILENAME
    if reg_file.is_file():
        try:
            raw = json.loads(reg_file.read_text(encoding="utf-8"))
            for item in raw.get("models", []):
                fname = item.get("filename")
                if fname:
                    registry_by_file[fname] = item
        except Exception:
            pass

    discovered: List[Dict[str, Any]] = []
    for pt_file in sorted(target_dir.glob("*.pt")):
        base = dict(registry_by_file.get(pt_file.name, {}))
        if not base:
            inspected = inspect_pt_checkpoint(pt_file)
            base = {
                "id": pt_file.stem,
                "filename": pt_file.name,
                "rel_path": f"models/{pt_file.name}",
                "label": f"{inspected['architecture'].upper()} ({pt_file.name})",
                "is_default": pt_file.name == "exp-v3.pt",
                "architecture": inspected["architecture"],
                "task": inspected["task"],
                "classes": ["Pothole"],
                "seed": inspected["seed"],
                "imgsz": inspected["imgsz"],
                "epochs": inspected["epochs"],
                "batch": inspected["batch"],
                "ultralytics_version": inspected["ultralytics_version"],
                "trained_date": inspected["trained_date"],
                "size_bytes": inspected["size_bytes"],
                "size_mb": inspected["size_mb"],
                "sha256": None,
                "val_metrics": inspected["val_metrics"],
            }
        base["abs_path"] = str(pt_file.resolve())
        base["exists"] = pt_file.is_file()
        discovered.append(base)

    # Ordenar: modelo por defecto primero (exp-v3.pt), luego por semilla / nombre
    discovered.sort(key=lambda m: (not bool(m.get("is_default", False)), str(m.get("filename", ""))))
    return discovered


def get_default_model_path(models_dir: Optional[Path] = None) -> Optional[str]:
    """Resuelve la ruta al modelo por defecto (env YOLO_WEIGHTS_PATH -> models/exp-v3.pt -> primer .pt)."""
    env_w = os.getenv("YOLO_WEIGHTS_PATH", "").strip()
    if env_w:
        p = Path(env_w)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.is_file():
            return str(p.resolve())

    models = discover_trained_models(models_dir=models_dir)
    if models:
        return str(models[0]["abs_path"])
    return None


def check_yolo_runtime() -> Dict[str, Any]:
    """Verifica disponibilidad de PyTorch, Ultralytics (>=8.4 para YOLO26) y aceleración GPU/CPU."""
    status: Dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "ultralytics_installed": False,
        "ultralytics_version": None,
        "yolo26_compatible": False,
        "device": "cpu",
        "cuda_available": False,
        "gpu_name": None,
        "ready": False,
        "message": "",
    }
    try:
        import torch  # type: ignore

        status["torch_installed"] = True
        status["torch_version"] = getattr(torch, "__version__", "unknown")
        if torch.cuda.is_available():
            status["cuda_available"] = True
            status["device"] = "cuda:0"
            try:
                status["gpu_name"] = torch.cuda.get_device_name(0)
            except Exception:
                status["gpu_name"] = "CUDA GPU"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            status["device"] = "mps"
    except Exception:
        pass

    try:
        import ultralytics  # type: ignore

        u_ver = str(getattr(ultralytics, "__version__", "0.0.0"))
        status["ultralytics_installed"] = True
        status["ultralytics_version"] = u_ver
        parts = [int(x) for x in u_ver.split(".")[:2] if x.isdigit()]
        status["yolo26_compatible"] = len(parts) >= 2 and (parts[0] > 8 or (parts[0] == 8 and parts[1] >= 4))
    except Exception:
        pass

    status["ready"] = bool(status["torch_installed"] and status["ultralytics_installed"])
    if status["ready"]:
        dev_label = status["gpu_name"] or status["device"].upper()
        compat_note = "" if status["yolo26_compatible"] else " (se recomienda ultralytics>=8.4.144 para YOLO26s-seg)"
        status["message"] = (
            f"Motor Ultralytics {status['ultralytics_version']} + PyTorch {status['torch_version']} "
            f"listo en {dev_label}{compat_note}."
        )
    else:
        status["message"] = (
            "Ultralytics/PyTorch no detectado en este entorno (se usará respaldo OpenCV hasta ejecutar: "
            "pip install ultralytics>=8.4.144 torch>=2.2.0)."
        )
    return status
