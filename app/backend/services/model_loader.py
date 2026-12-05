"""Pemuat model klasifikasi terlatih (.joblib scikit-learn/pipeline & .pth PyTorch opsional)."""

from __future__ import annotations

import importlib
import logging
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from core.config import CLASS_INDEX_MAP, DATASET_CLASS_ALIASES, settings

logger = logging.getLogger(__name__)

try:
    import joblib

    JOBLIB_AVAILABLE = True
except ImportError:
    joblib = None
    JOBLIB_AVAILABLE = False

try:
    import sklearn  # noqa: F401

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    TORCH_AVAILABLE = False

try:
    import torchvision.models as tv_models
    from torchvision import transforms as tv_transforms

    TORCHVISION_AVAILABLE = True
except ImportError:
    tv_models = None
    tv_transforms = None
    TORCHVISION_AVAILABLE = False


@dataclass
class LoadedJoblibBundle:
    """Wadah bundel model klasik terlatih (Random Forest, SVM RBF, Cfg, Bounds)."""

    rf_model: Any
    svm_model: Any
    cfg: Any
    bounds: Any
    feature_names: list[str]
    classes: list[str]
    paket_versi: str
    file_path: Path
    mtime: float


@dataclass
class LoadedTorchBundle:
    """Wadah model PyTorch siap inferensi beserta metadata kelas dan ukuran input."""

    model: Any
    file_path: Path
    mtime: float
    arch: str
    input_size: int
    class_index_map: dict[int, str] = field(default_factory=lambda: dict(CLASS_INDEX_MAP))
    device: str = "cpu"
    metadata: dict[str, Any] = field(default_factory=dict)


_JOBLIB_CACHE: dict[str, LoadedJoblibBundle] = {}
_TORCH_CACHE: dict[str, LoadedTorchBundle] = {}
_EVAL_TRANSFORMS_CACHE: dict[int, Any] = {}


def ensure_pipeline_package() -> None:
    """Pastikan paket `pipeline` dari src/pipeline dapat diimpor oleh backend dan joblib."""
    src_str = str(settings.SRC_DIR)
    if settings.SRC_DIR.is_dir() and src_str not in sys.path:
        sys.path.insert(0, src_str)

    if "pipeline" in sys.modules:
        return

    try:
        importlib.import_module("pipeline.config")
        return
    except ModuleNotFoundError as exc:
        # src/pipeline/__init__.py mengimpor reporting (butuh pandas). Bila pandas tidak
        # terpasang di environment inferensi, daftarkan namespace paket agar submodul
        # inferensi (config, preprocess, segment, morphology, features, rules) tetap berjalan.
        pipeline_dir = settings.SRC_DIR / "pipeline"
        if not pipeline_dir.is_dir() or exc.name in {"pipeline", "pipeline.config"}:
            raise
        pkg = types.ModuleType("pipeline")
        pkg.__path__ = [str(pipeline_dir)]
        pkg.__package__ = "pipeline"
        sys.modules["pipeline"] = pkg
        try:
            importlib.import_module("pipeline.config")
        except Exception:
            sys.modules.pop("pipeline", None)
            raise


def _canonicalize_class_name(raw_name: str, fallback_idx: int) -> str:
    key = str(raw_name).strip().lower()
    if key in DATASET_CLASS_ALIASES:
        return DATASET_CLASS_ALIASES[key]
    return CLASS_INDEX_MAP.get(fallback_idx, "sehat")


def _extract_class_map(checkpoint: dict[str, Any]) -> dict[int, str]:
    """Petakan label kelas dari metadata checkpoint ke kelas kanonik aplikasi."""
    if "idx_to_class" in checkpoint and isinstance(checkpoint["idx_to_class"], dict):
        mapped: dict[int, str] = {}
        for k, v in checkpoint["idx_to_class"].items():
            idx = int(k)
            mapped[idx] = _canonicalize_class_name(str(v), idx)
        if mapped:
            return mapped

    if "class_to_idx" in checkpoint and isinstance(checkpoint["class_to_idx"], dict):
        mapped = {}
        for name, idx in checkpoint["class_to_idx"].items():
            mapped[int(idx)] = _canonicalize_class_name(str(name), int(idx))
        if mapped:
            return mapped

    for key in ("class_names", "classes", "labels"):
        seq = checkpoint.get(key)
        if isinstance(seq, (list, tuple)) and seq:
            return {idx: _canonicalize_class_name(str(name), idx) for idx, name in enumerate(seq)}

    return dict(CLASS_INDEX_MAP)


def _discover_joblib_files() -> list[Path]:
    """Temukan berkas bundel .joblib/.pkl di direktori models/."""
    models_dir = settings.MODELS_DIR
    if not models_dir.exists() or not models_dir.is_dir():
        return []

    return sorted(
        [
            p
            for p in models_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".joblib", ".pkl"}
        ],
        key=lambda p: (p.name != settings.JOBLIB_BUNDLE_FILENAME, p.name.lower()),
    )


def _discover_pth_files() -> list[Path]:
    """Temukan seluruh berkas .pth/.pt di direktori models/ dengan prioritas small lalu large."""
    models_dir = settings.MODELS_DIR
    if not models_dir.exists() or not models_dir.is_dir():
        return []

    return sorted(
        [
            p
            for p in models_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".pth", ".pt"}
        ],
        key=lambda p: (
            0 if p.name == settings.MODEL_FILENAME else (1 if p.name == settings.MODEL_LARGE_FILENAME else 2),
            p.name.lower(),
        ),
    )


def _load_joblib_bundle_from_path(bundle_path: Path) -> LoadedJoblibBundle:
    """Muat dan validasi berkas bundel model klasik (.joblib)."""
    if not JOBLIB_AVAILABLE or not SKLEARN_AVAILABLE:
        raise RuntimeError(
            "Paket joblib dan scikit-learn belum terpasang di environment backend."
        )

    ensure_pipeline_package()
    loaded = joblib.load(str(bundle_path))
    if not isinstance(loaded, dict):
        raise ValueError("Format bundel .joblib harus berupa dictionary.")

    required_keys = ("model", "cfg", "bounds", "feature_names")
    missing = [key for key in required_keys if key not in loaded]
    if missing:
        raise ValueError(f"Bundel .joblib tidak memiliki kunci wajib: {', '.join(missing)}.")

    raw_classes = loaded.get("classes") or [CLASS_INDEX_MAP[i] for i in sorted(CLASS_INDEX_MAP)]
    classes = [_canonicalize_class_name(str(name), idx) for idx, name in enumerate(raw_classes)]

    return LoadedJoblibBundle(
        rf_model=loaded["model"],
        svm_model=loaded.get("svm"),
        cfg=loaded["cfg"],
        bounds=loaded["bounds"],
        feature_names=[str(name) for name in loaded["feature_names"]],
        classes=classes,
        paket_versi=str(loaded.get("paket_versi", "unknown")),
        file_path=bundle_path,
        mtime=bundle_path.stat().st_mtime,
    )


def load_joblib_bundle() -> Optional[LoadedJoblibBundle]:
    """Muat model_bundle.joblib dari models/ dengan caching otomatis berbasis mtime."""
    joblib_files = _discover_joblib_files()
    if not joblib_files:
        _JOBLIB_CACHE.pop("active", None)
        return None

    bundle_path = joblib_files[0]
    mtime = bundle_path.stat().st_mtime
    cached = _JOBLIB_CACHE.get("active")
    if cached is not None and cached.file_path == bundle_path and cached.mtime == mtime:
        return cached

    bundle = _load_joblib_bundle_from_path(bundle_path)
    _JOBLIB_CACHE["active"] = bundle
    logger.info(
        "Berhasil memuat bundel model klasik %s (paket pipeline v%s, %d fitur)",
        bundle_path.name,
        bundle.paket_versi,
        len(bundle.feature_names),
    )
    return bundle


def predict_with_sklearn_model(
    bundle: LoadedJoblibBundle,
    method: str,
    features: dict[str, float],
) -> tuple[str, float, dict[str, float], str]:
    """Jalankan inferensi Random Forest atau SVM RBF dari model_bundle.joblib."""
    if method == "random_forest":
        estimator = bundle.rf_model
        arch_label = type(estimator).__name__
    elif method == "svm_rbf":
        if bundle.svm_model is None:
            raise ValueError("Model SVM RBF tidak tersedia di dalam bundel .joblib.")
        estimator = bundle.svm_model
        arch_label = "SVC RBF + StandardScaler"
    else:
        raise ValueError(f"Metode klasik '{method}' tidak dikenali.")

    missing_features = [name for name in bundle.feature_names if name not in features]
    if missing_features:
        raise ValueError(f"Fitur pipeline tidak lengkap: {', '.join(missing_features)}")

    x = np.array([[float(features[name]) for name in bundle.feature_names]], dtype=np.float64)
    class_probs: dict[str, float] = {"sehat": 0.0, "menguning": 0.0, "kering": 0.0}

    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(x)[0]
        raw_classes = list(getattr(estimator, "classes_", range(len(probs))))
        for cls_val, prob in zip(raw_classes, probs):
            if isinstance(cls_val, (int, np.integer)):
                idx = int(cls_val)
                raw_name = bundle.classes[idx] if 0 <= idx < len(bundle.classes) else CLASS_INDEX_MAP.get(idx, "sehat")
                label = _canonicalize_class_name(raw_name, idx)
            else:
                label = _canonicalize_class_name(str(cls_val), 2)
            if label in class_probs:
                class_probs[label] = round(class_probs[label] + float(prob), 4)
    else:
        pred = estimator.predict(x)[0]
        if isinstance(pred, (int, np.integer)):
            idx = int(pred)
            raw_name = bundle.classes[idx] if 0 <= idx < len(bundle.classes) else CLASS_INDEX_MAP.get(idx, "sehat")
            label = _canonicalize_class_name(raw_name, idx)
        else:
            label = _canonicalize_class_name(str(pred), 2)
        class_probs[label] = 1.0

    best_label = max(class_probs, key=lambda k: class_probs[k])
    confidence = round(class_probs[best_label], 4)
    return best_label, confidence, class_probs, arch_label


def _resolve_arch_alias(raw_arch: str) -> str:
    """Normalisasi nama varian checkpoint (mis. 'small'/'large' dari src/pipeline/cnn.py)."""
    norm = str(raw_arch).strip().lower().replace("-", "_")
    aliases = {
        "small": "mobilenet_v3_small",
        "mobilenetv3_small": "mobilenet_v3_small",
        "mobilenet_v3_small": "mobilenet_v3_small",
        "large": "mobilenet_v3_large",
        "mobilenetv3_large": "mobilenet_v3_large",
        "mobilenet_v3_large": "mobilenet_v3_large",
    }
    return aliases.get(norm, norm)


def _infer_arch_from_state_dict(state_dict: dict[str, Any], default_arch: str) -> str:
    """Tebak arsitektur backbone umum apabila checkpoint hanya berisi state_dict mentah."""
    keys = list(state_dict.keys())
    joined = " ".join(keys[:30])

    if "classifier.3.weight" in state_dict and "features.0.0.weight" in state_dict:
        in_features = state_dict["classifier.3.weight"].shape[1]
        return "mobilenet_v3_small" if in_features == 1024 else "mobilenet_v3_large"
    if "fc.weight" in state_dict and "layer4.0" in joined:
        in_features = state_dict["fc.weight"].shape[1]
        return "resnet50" if in_features == 2048 else "resnet18"
    if "classifier.1.weight" in state_dict and "features.8.0.weight" in state_dict:
        return "efficientnet_b0"
    if "classifier.weight" in state_dict and "features.denseblock1" in joined:
        return "densenet121"
    return _resolve_arch_alias(default_arch)


def _build_torchvision_model(arch: str, num_classes: int) -> Any:
    """Bangun kerangka arsitektur torchvision tanpa mengunduh bobot internet."""
    if not TORCHVISION_AVAILABLE:
        raise RuntimeError(
            "Paket torchvision belum terpasang sehingga state_dict .pth tidak dapat direkonstruksi."
        )

    arch_norm = _resolve_arch_alias(arch)
    if arch_norm == "mobilenet_v3_small":
        model = tv_models.mobilenet_v3_small(weights=None)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model
    if arch_norm == "mobilenet_v3_large":
        model = tv_models.mobilenet_v3_large(weights=None)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model
    if arch_norm == "resnet18":
        model = tv_models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch_norm == "resnet34":
        model = tv_models.resnet34(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch_norm == "resnet50":
        model = tv_models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch_norm == "efficientnet_b0":
        model = tv_models.efficientnet_b0(weights=None)
        in_f = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_f, num_classes)
        return model
    if arch_norm == "densenet121":
        model = tv_models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model

    raise ValueError(f"Arsitektur model '{arch}' belum didukung otomatis.")


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def _load_pth_bundle(model_path: Path) -> LoadedTorchBundle:
    """Muat berkas .pth/.pt (mendukung TorchScript, checkpoint dict, state_dict, atau full nn.Module)."""
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "PyTorch (torch) belum terpasang di environment backend. "
            "Pasang torch & torchvision terlebih dahulu sebelum menjalankan inferensi .pth."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mtime = model_path.stat().st_mtime

    try:
        scripted = torch.jit.load(str(model_path), map_location=device)
        scripted.eval()
        return LoadedTorchBundle(
            model=scripted,
            file_path=model_path,
            mtime=mtime,
            arch="torchscript",
            input_size=settings.MODEL_INPUT_SIZE,
            device=device,
        )
    except Exception:
        pass

    loaded_obj = torch.load(str(model_path), map_location=device, weights_only=False)

    if isinstance(loaded_obj, nn.Module):
        loaded_obj.eval()
        loaded_obj.to(device)
        return LoadedTorchBundle(
            model=loaded_obj,
            file_path=model_path,
            mtime=mtime,
            arch=type(loaded_obj).__name__,
            input_size=settings.MODEL_INPUT_SIZE,
            device=device,
        )

    if isinstance(loaded_obj, dict):
        class_map = _extract_class_map(loaded_obj)
        raw_arch = (
            loaded_obj.get("variant")
            or loaded_obj.get("arch")
            or loaded_obj.get("model_name")
            or loaded_obj.get("backbone")
            or settings.MODEL_ARCH
        )
        arch_hint = _resolve_arch_alias(str(raw_arch))
        input_size = int(
            loaded_obj.get("ukuran")
            or loaded_obj.get("img_size")
            or loaded_obj.get("input_size")
            or settings.MODEL_INPUT_SIZE
        )
        metadata = (
            dict(loaded_obj["keterangan"])
            if isinstance(loaded_obj.get("keterangan"), dict)
            else {}
        )

        if isinstance(loaded_obj.get("model"), nn.Module):
            model = loaded_obj["model"]
            model.eval()
            model.to(device)
            return LoadedTorchBundle(
                model=model,
                file_path=model_path,
                mtime=mtime,
                arch=arch_hint,
                input_size=input_size,
                class_index_map=class_map,
                device=device,
                metadata=metadata,
            )

        state_dict = None
        for key in ("model_state_dict", "state_dict", "weights"):
            if key in loaded_obj and isinstance(loaded_obj[key], dict):
                state_dict = loaded_obj[key]
                break
        if state_dict is None and all(isinstance(v, torch.Tensor) for v in loaded_obj.values()):
            state_dict = loaded_obj

        if state_dict is None:
            raise ValueError(
                "Format dictionary .pth tidak dikenali (tidak ditemukan 'state_dict' atau 'model_state_dict')."
            )

        cleaned_sd = _strip_module_prefix(state_dict)
        resolved_arch = _infer_arch_from_state_dict(cleaned_sd, arch_hint)
        num_classes = len(class_map)
        model = _build_torchvision_model(resolved_arch, num_classes)
        model.load_state_dict(cleaned_sd, strict=True)
        model.eval()
        model.to(device)

        return LoadedTorchBundle(
            model=model,
            file_path=model_path,
            mtime=mtime,
            arch=resolved_arch,
            input_size=input_size,
            class_index_map=class_map,
            device=device,
            metadata=metadata,
        )

    raise ValueError("Berkas .pth tidak berisi nn.Module maupun state_dict yang valid.")


def _select_pth_file(pth_files: list[Path], model_name: str) -> Optional[Path]:
    """Pilih berkas .pth yang sesuai untuk 'mobilenet', 'mobilenet_small', atau 'mobilenet_large'."""
    if not pth_files:
        return None

    if model_name == "mobilenet_large":
        for p in pth_files:
            if p.name == settings.MODEL_LARGE_FILENAME:
                return p
        for p in pth_files:
            if "large" in p.name.lower():
                return p
        return pth_files[0]

    # Default 'mobilenet' dan 'mobilenet_small': prioritaskan small (macro-F1 uji 1.0000, lebih ringan)
    for p in pth_files:
        if p.name == settings.MODEL_FILENAME:
            return p
    for p in pth_files:
        if "small" in p.name.lower():
            return p
    return pth_files[0]


def get_model_status() -> dict[str, Any]:
    """Laporkan status direktori models/, ketersediaan bundel .joblib dan .pth."""
    joblib_files = _discover_joblib_files()
    pth_files = _discover_pth_files()

    bundle_ready = False
    bundle_error: Optional[str] = None
    bundle_file: Optional[str] = None
    bundle_arch: Optional[str] = None
    bundle_version: Optional[str] = None
    bundle_bounds: Optional[dict[str, int]] = None
    available_classifiers: list[str] = ["baseline_hsv"]

    if joblib_files:
        try:
            jb = load_joblib_bundle()
            if jb is not None:
                bundle_ready = True
                bundle_file = jb.file_path.name
                bundle_version = jb.paket_versi
                bundle_bounds = {
                    "b_hi": int(jb.bounds.b_hi),
                    "y_hi": int(jb.bounds.y_hi),
                    "g_hi": int(jb.bounds.g_hi),
                }
                available_classifiers.append("random_forest")
                if jb.svm_model is not None:
                    available_classifiers.append("svm_rbf")
                    bundle_arch = f"RandomForest + SVM RBF ({len(jb.feature_names)} fitur)"
                else:
                    bundle_arch = f"RandomForest ({len(jb.feature_names)} fitur)"
        except Exception as exc:
            bundle_error = str(exc)
    elif "active" in _JOBLIB_CACHE:
        _JOBLIB_CACHE.clear()

    pth_ready = False
    pth_error: Optional[str] = None
    pth_file: Optional[str] = None
    pth_arch: Optional[str] = None

    if pth_files and TORCH_AVAILABLE:
        try:
            tb = load_classifier_model("mobilenet")
            if tb is not None:
                pth_ready = True
                pth_file = tb.file_path.name
                pth_arch = tb.arch
                available_classifiers.append("mobilenet")
                has_small = any(
                    p.name == settings.MODEL_FILENAME or "small" in p.name.lower()
                    for p in pth_files
                )
                has_large = any(
                    p.name == settings.MODEL_LARGE_FILENAME or "large" in p.name.lower()
                    for p in pth_files
                )
                if has_small:
                    available_classifiers.append("mobilenet_small")
                if has_large:
                    available_classifiers.append("mobilenet_large")
        except Exception as exc:
            pth_error = str(exc)
    elif pth_files and not TORCH_AVAILABLE:
        pth_error = "Berkas .pth ditemukan tetapi PyTorch (torch) belum terpasang."
    elif _TORCH_CACHE:
        _TORCH_CACHE.clear()

    model_ready = pth_ready or bundle_ready
    active_model_file = pth_file if pth_ready else (bundle_file if bundle_ready else None)
    active_arch = pth_arch if pth_ready else (bundle_arch if bundle_ready else None)
    load_error = None if model_ready else (pth_error or bundle_error)

    return {
        "models_dir": str(settings.MODELS_DIR),
        "expected_bundle_file": settings.JOBLIB_BUNDLE_FILENAME,
        "expected_model_file": settings.MODEL_FILENAME,
        "available_joblib_files": [p.name for p in joblib_files],
        "available_pth_files": [p.name for p in pth_files],
        "joblib_available": JOBLIB_AVAILABLE,
        "sklearn_available": SKLEARN_AVAILABLE,
        "torch_available": TORCH_AVAILABLE,
        "torchvision_available": TORCHVISION_AVAILABLE,
        "bundle_ready": bundle_ready,
        "bundle_file": bundle_file,
        "bundle_arch": bundle_arch,
        "pth_ready": pth_ready,
        "pth_file": pth_file,
        "pth_arch": pth_arch,
        "model_ready": model_ready,
        "active_model_file": active_model_file,
        "active_arch": active_arch,
        "bundle_version": bundle_version,
        "bundle_bounds": bundle_bounds,
        "available_classifiers": available_classifiers,
        "load_error": load_error,
    }


def reload_models() -> dict[str, Any]:
    """Bersihkan cache model (.joblib & .pth) lalu muat ulang dari folder models/."""
    _JOBLIB_CACHE.clear()
    _TORCH_CACHE.clear()
    _EVAL_TRANSFORMS_CACHE.clear()
    return get_model_status()


def load_classifier_model(model_name: str = "mobilenet") -> Optional[LoadedTorchBundle]:
    """Muat model .pth ('mobilenet', 'mobilenet_small', 'mobilenet_large') dengan caching mtime."""
    if model_name not in {"mobilenet", "mobilenet_small", "mobilenet_large"}:
        return None

    pth_files = _discover_pth_files()
    if not pth_files:
        _TORCH_CACHE.clear()
        return None

    model_path = _select_pth_file(pth_files, model_name)
    if model_path is None or not TORCH_AVAILABLE:
        return None

    cache_key = str(model_path.resolve())
    mtime = model_path.stat().st_mtime
    cached = _TORCH_CACHE.get(cache_key)
    if cached is not None and cached.file_path == model_path and cached.mtime == mtime:
        return cached

    bundle = _load_pth_bundle(model_path)
    _TORCH_CACHE[cache_key] = bundle
    logger.info("Berhasil memuat model PyTorch %s (%s)", model_path.name, bundle.arch)
    return bundle


def _get_eval_transform(ukuran: int) -> Any:
    """Transformasi evaluasi tetap, identik dengan src/pipeline/cnn.py:buat_transform(latih=False)."""
    if ukuran not in _EVAL_TRANSFORMS_CACHE:
        _EVAL_TRANSFORMS_CACHE[ukuran] = tv_transforms.Compose(
            [
                tv_transforms.Resize(int(round(ukuran * 256 / 224))),
                tv_transforms.CenterCrop(ukuran),
                tv_transforms.ToTensor(),
                tv_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )
    return _EVAL_TRANSFORMS_CACHE[ukuran]


def predict_with_torch_model(bundle: LoadedTorchBundle, bgr_image: np.ndarray) -> tuple[str, float, dict[str, float]]:
    """Jalankan inferensi PyTorch identik dengan src/pipeline/cnn.py:prediksi_bgr + resize_long_side."""
    ensure_pipeline_package()
    from pipeline.config import IMG_SIZE
    from pipeline.io_utils import resize_long_side

    bgr_pre = resize_long_side(bgr_image, IMG_SIZE)

    if TORCHVISION_AVAILABLE and tv_transforms is not None:
        rgb = np.ascontiguousarray(bgr_pre[:, :, ::-1])
        pil_img = Image.fromarray(rgb)
        tf = _get_eval_transform(bundle.input_size)
        tensor = tf(pil_img).unsqueeze(0).to(bundle.device)
    else:
        rgb = cv2.cvtColor(bgr_pre, cv2.COLOR_BGR2RGB)
        short_target = int(round(bundle.input_size * 256 / 224))
        h, w = rgb.shape[:2]
        scale = short_target / float(min(h, w))
        new_w, new_h = max(bundle.input_size, int(round(w * scale))), max(bundle.input_size, int(round(h * scale)))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        y0 = (new_h - bundle.input_size) // 2
        x0 = (new_w - bundle.input_size) // 2
        cropped = resized[y0 : y0 + bundle.input_size, x0 : x0 + bundle.input_size]
        arr = cropped.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        chw = np.transpose((arr - mean) / std, (2, 0, 1))[None, ...]
        tensor = torch.from_numpy(chw).to(bundle.device)

    with torch.no_grad():
        logits = bundle.model(tensor)
        probs_tensor = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    class_probs: dict[str, float] = {"sehat": 0.0, "menguning": 0.0, "kering": 0.0}
    for idx, prob in enumerate(probs_tensor.tolist()):
        label = bundle.class_index_map.get(idx, CLASS_INDEX_MAP.get(idx, "sehat"))
        if label in class_probs:
            class_probs[label] = round(class_probs[label] + float(prob), 4)

    best_label = max(class_probs, key=lambda k: class_probs[k])
    confidence = round(class_probs[best_label], 4)
    return best_label, confidence, class_probs
