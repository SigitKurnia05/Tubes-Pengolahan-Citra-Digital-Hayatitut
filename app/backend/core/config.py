"""Konfigurasi dasar untuk layanan backend FastAPI."""

import json
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent.parent

# Muat file .env di app/backend/.env bila tersedia
load_dotenv(BASE_DIR / ".env")

# Batas hue default diselaraskan dengan hasil penyetelan pada results/03_konfigurasi.json
# (b_hi=24, y_hi=34, g_hi=90) dalam rentang inklusif OpenCV HSV: H (0-179), S (0-255), V (0-255)
DEFAULT_HSV_THRESHOLDS = {
    "s_min": 25,
    "v_max_bg": 235,
    "hue_brown": (0, 23),
    "hue_yellow": (24, 33),
    "hue_green": (34, 90),
}

# Ambang default baseline klasik dari results/02_konfigurasi_baseline.json
DEFAULT_BASELINE_THRESHOLDS = {
    "t_brown": 0.06,
    "t_yellow": 0.03,
}


def _load_baseline_thresholds() -> dict[str, float]:
    """Muat ambang aturan baseline terlatih dari results/02_konfigurasi_baseline.json."""
    cfg_path = REPO_ROOT / "results" / "02_konfigurasi_baseline.json"
    if not cfg_path.is_file():
        return dict(DEFAULT_BASELINE_THRESHOLDS)
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return {
            "t_brown": float(data.get("t_brown", DEFAULT_BASELINE_THRESHOLDS["t_brown"])),
            "t_yellow": float(data.get("t_yellow", DEFAULT_BASELINE_THRESHOLDS["t_yellow"])),
        }
    except Exception:
        return dict(DEFAULT_BASELINE_THRESHOLDS)


BASELINE_THRESHOLDS = _load_baseline_thresholds()

# Urutan index kelas mengikuti urutan alfabetis folder dataset AJLCD-2025:
# 0: Cholorosis -> menguning, 1: Dried Leaf -> kering, 2: Healthy -> sehat
CLASS_INDEX_MAP: dict[int, str] = {
    0: "menguning",
    1: "kering",
    2: "sehat",
}

DATASET_CLASS_ALIASES: dict[str, str] = {
    "cholorosis": "menguning",
    "chlorosis": "menguning",
    "menguning": "menguning",
    "yellow": "menguning",
    "dried leaf": "kering",
    "dried_leaf": "kering",
    "dried": "kering",
    "kering": "kering",
    "brown": "kering",
    "healthy": "sehat",
    "sehat": "sehat",
    "green": "sehat",
}


def _resolve_models_dir() -> Path:
    env_dir = os.getenv("MODELS_DIR", "").strip()
    if not env_dir:
        return (REPO_ROOT / "models").resolve()
    candidate = Path(env_dir)
    if candidate.is_absolute():
        return candidate.resolve()
    return (BASE_DIR / candidate).resolve()


def _parse_cors_origins() -> list[str]:
    raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class Settings:
    """Kerangka pengaturan aplikasi backend."""

    PROJECT_NAME: str = "Jasmine Leaf Condition Classification API"
    VERSION: str = "0.4.0"
    API_PREFIX: str = "/api"
    APP_ENV: str = os.getenv("APP_ENV", "development")
    ALLOWED_ORIGINS: list[str] = _parse_cors_origins()
    MODELS_DIR: Path = _resolve_models_dir()
    JOBLIB_BUNDLE_FILENAME: str = os.getenv("JOBLIB_BUNDLE_FILENAME", "model_bundle.joblib")
    MODEL_FILENAME: str = os.getenv("MODEL_FILENAME", "mobilenetv3_small_pcd.pth")
    MODEL_LARGE_FILENAME: str = os.getenv("MODEL_LARGE_FILENAME", "mobilenetv3_large_pcd.pth")
    MODEL_ARCH: str = os.getenv("MODEL_ARCH", "mobilenet_v3_small")
    MODEL_INPUT_SIZE: int = int(os.getenv("MODEL_INPUT_SIZE", "224"))
    SRC_DIR: Path = REPO_ROOT / "src"
    # Normalisasi white balance klasik: "none" (bawaan) atau "whitepatch".
    # Hanya cocok bila latar foto putih (kertas putih); lihat notebook 05 / results/05b.
    WHITE_BALANCE: str = os.getenv("WHITE_BALANCE", "none").strip().lower()


settings = Settings()
