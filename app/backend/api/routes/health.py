"""Router pengecekan status layanan dan kesiapan model."""

from fastapi import APIRouter

from core.config import BASELINE_THRESHOLDS, DEFAULT_HSV_THRESHOLDS, settings
from services.model_loader import get_model_status, reload_models

router = APIRouter()


@router.get("/health")
async def health_check():
    """Periksa status layanan API serta ketersediaan model (.joblib / .pth) di folder models/."""
    model_status = get_model_status()
    return {
        "status": "ok",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "model_ready": model_status["model_ready"],
        "active_fallback": "baseline_hsv",
        "default_hsv_thresholds": DEFAULT_HSV_THRESHOLDS,
        "baseline_thresholds": BASELINE_THRESHOLDS,
        **model_status,
    }


@router.post("/health/reload-model")
async def reload_model_endpoint():
    """Muat ulang cache dan periksa berkas model terbaru di folder models/."""
    model_status = reload_models()
    return {
        "status": "ok",
        "reloaded": True,
        **model_status,
    }
