"""Router endpoint klasifikasi kondisi daun melati (sehat, kering, menguning)."""

import json
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from schemas.prediction import (
    ClassifierMethod,
    FramePredictionRequest,
    HsvThresholdParams,
    PredictionResponse,
)
from services.classification_service import run_classification_pipeline

router = APIRouter()


@router.post("/image", response_model=PredictionResponse)
async def predict_uploaded_image(
    file: UploadFile = File(...),
    method: ClassifierMethod = Form("random_forest"),
    hsv_params: Optional[str] = Form(None),
    include_stages: bool = Form(True),
):
    """Klasifikasi kondisi daun melati dari berkas citra yang diunggah."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Berkas gambar kosong.")

    parsed_hsv: Optional[HsvThresholdParams] = None
    if hsv_params:
        try:
            parsed_hsv = HsvThresholdParams.model_validate(json.loads(hsv_params))
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Format hsv_params tidak valid: {exc}",
            ) from exc

    try:
        return run_classification_pipeline(
            image_bytes=raw_bytes,
            method=method,
            hsv_params=parsed_hsv,
            include_stages=include_stages,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/frame", response_model=PredictionResponse)
async def predict_camera_frame(payload: FramePredictionRequest):
    """Klasifikasi kondisi daun melati dari tangkapan frame webcam beserta parameter HSV."""
    try:
        return run_classification_pipeline(
            image_base64=payload.image_base64,
            method=payload.method,
            hsv_params=payload.hsv_params,
            include_stages=payload.include_stages,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
