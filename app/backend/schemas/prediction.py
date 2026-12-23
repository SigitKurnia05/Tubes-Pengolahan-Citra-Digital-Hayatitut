"""Skema request dan response untuk klasifikasi kondisi daun melati."""

from typing import Literal, Optional
from pydantic import BaseModel, Field

from core.config import DEFAULT_HSV_THRESHOLDS

LeafClass = Literal["sehat", "kering", "menguning"]
ClassifierMethod = Literal[
    "mobilenet",
    "mobilenet_small",
    "mobilenet_large",
    "random_forest",
    "svm_rbf",
    "baseline_hsv",
]


class HsvThresholdParams(BaseModel):
    """Parameter ambang kalibrasi ruang warna HSV dari slider antarmuka."""

    s_min: int = Field(default=DEFAULT_HSV_THRESHOLDS["s_min"], ge=0, le=255)
    v_max_bg: int = Field(default=DEFAULT_HSV_THRESHOLDS["v_max_bg"], ge=0, le=255)
    hue_brown: tuple[int, int] = DEFAULT_HSV_THRESHOLDS["hue_brown"]
    hue_yellow: tuple[int, int] = DEFAULT_HSV_THRESHOLDS["hue_yellow"]
    hue_green: tuple[int, int] = DEFAULT_HSV_THRESHOLDS["hue_green"]


class FramePredictionRequest(BaseModel):
    """Skema input untuk pemrosesan satu frame dari webcam."""

    image_base64: str
    method: ClassifierMethod = "random_forest"
    hsv_params: Optional[HsvThresholdParams] = None
    include_stages: bool = False


class PredictionResponse(BaseModel):
    """Skema keluaran hasil klasifikasi dan visualisasi peta warna HSV."""

    predicted_class: LeafClass
    confidence: Optional[float] = None
    class_probabilities: dict[str, float] = Field(default_factory=dict)
    color_percentages: dict[str, float] = Field(default_factory=dict)
    region_stats: dict[str, float] = Field(default_factory=dict)
    processing_time_ms: Optional[float] = None
    overlay_image_base64: Optional[str] = None
    pipeline_stages: dict[str, str] = Field(default_factory=dict)
    leaf_detected: bool = True
    method_requested: str = "random_forest"
    method_used: str = "baseline_hsv_fallback"
    model_loaded: bool = False
    model_filename: Optional[str] = None
    model_notice: Optional[str] = None
