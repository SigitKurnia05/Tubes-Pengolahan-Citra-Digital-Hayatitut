"""Layanan inferensi utama yang menjalankan pipeline 5 tahap dan klasifikasi kondisi daun melati."""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Optional

import cv2
import numpy as np

from core.config import BASELINE_THRESHOLDS, DEFAULT_HSV_THRESHOLDS, settings
from schemas.prediction import HsvThresholdParams, PredictionResponse
from services.model_loader import (
    ensure_pipeline_package,
    load_classifier_model,
    load_joblib_bundle,
    predict_with_sklearn_model,
    predict_with_torch_model,
)
from utils.image_utils import decode_base64_image, decode_image_bytes, encode_image_to_base64


def _normalize_hsv_params(hsv_params: Optional[dict[str, Any] | HsvThresholdParams]) -> dict[str, Any]:
    """Normalisasi parameter ambang HSV agar selalu berada dalam rentang OpenCV valid."""
    if isinstance(hsv_params, HsvThresholdParams):
        raw = hsv_params.model_dump()
    elif isinstance(hsv_params, dict):
        raw = {**DEFAULT_HSV_THRESHOLDS, **hsv_params}
    else:
        raw = dict(DEFAULT_HSV_THRESHOLDS)

    def _clamp_range(val: tuple[int, int] | list[int], max_val: int = 179) -> tuple[int, int]:
        lo = max(0, min(max_val, int(val[0])))
        hi = max(0, min(max_val, int(val[1])))
        return (min(lo, hi), max(lo, hi))

    return {
        "s_min": max(0, min(255, int(raw.get("s_min", DEFAULT_HSV_THRESHOLDS["s_min"])))),
        "v_max_bg": max(0, min(255, int(raw.get("v_max_bg", DEFAULT_HSV_THRESHOLDS["v_max_bg"])))),
        "hue_brown": _clamp_range(raw.get("hue_brown", DEFAULT_HSV_THRESHOLDS["hue_brown"])),
        "hue_yellow": _clamp_range(raw.get("hue_yellow", DEFAULT_HSV_THRESHOLDS["hue_yellow"])),
        "hue_green": _clamp_range(raw.get("hue_green", DEFAULT_HSV_THRESHOLDS["hue_green"])),
    }


def _resize_longest_side(image: np.ndarray, target_longest: int = 512) -> np.ndarray:
    """Ubah ukuran citra dengan mempertahankan rasio aspek agar sisi terpanjang <= target_longest."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest == target_longest:
        return image
    scale = target_longest / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, new_h), interpolation=interp)


def _preprocess_image(bgr_image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tahap 1: Resize 512 px, Gaussian blur 5x5, dan CLAHE pada kanal V ruang HSV."""
    resized = _resize_longest_side(bgr_image, 512)
    blurred = cv2.GaussianBlur(resized, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v_clahe = clahe.apply(v_ch)

    hsv_clahe = cv2.merge([h_ch, s_ch, v_clahe])
    bgr_clahe = cv2.cvtColor(hsv_clahe, cv2.COLOR_HSV2BGR)
    return resized, bgr_clahe, hsv_clahe


def _segment_leaf_and_zones(
    hsv_image: np.ndarray, params: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tahap 2: Segmentasi daun terhadap latar putih/terang dan pemetaan zona hue."""
    h_ch = hsv_image[:, :, 0]
    s_ch = hsv_image[:, :, 1]
    v_ch = hsv_image[:, :, 2]

    leaf_mask = (s_ch >= params["s_min"]) & (v_ch <= params["v_max_bg"]) & (v_ch >= 15)
    leaf_mask_u8 = (leaf_mask.astype(np.uint8)) * 255

    b_lo, b_hi = params["hue_brown"]
    y_lo, y_hi = params["hue_yellow"]
    g_lo, g_hi = params["hue_green"]

    brown_mask = (h_ch >= b_lo) & (h_ch <= b_hi)
    yellow_mask = (h_ch >= y_lo) & (h_ch <= y_hi)
    green_mask = (h_ch >= g_lo) & (h_ch <= g_hi)
    return leaf_mask_u8, green_mask, yellow_mask, brown_mask


def _apply_morphology(leaf_mask_u8: np.ndarray) -> np.ndarray:
    """Tahap 3: Morphological filtering (opening elips 3x3 lalu closing elips 5x5)."""
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(leaf_mask_u8, cv2.MORPH_OPEN, kernel_open)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close)
    return closed


def _find_largest_bbox(mask_u8: np.ndarray) -> tuple[Optional[tuple[int, int, int, int]], int, int]:
    """Ambil bounding box region terbesar, luasnya, serta jumlah region dari masker 0/255."""
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    largest_bbox: Optional[tuple[int, int, int, int]] = None
    largest_area = 0
    region_count = max(0, num_labels - 1)

    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area > largest_area:
            largest_area = area
            x = int(stats[label_idx, cv2.CC_STAT_LEFT])
            y = int(stats[label_idx, cv2.CC_STAT_TOP])
            bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            largest_bbox = (x, y, bw, bh)

    return largest_bbox, largest_area, region_count


def _extract_regions_and_features(
    clean_mask_u8: np.ndarray,
    green_mask: np.ndarray,
    yellow_mask: np.ndarray,
    brown_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, float], dict[str, float], Optional[tuple[int, int, int, int]], bool]:
    """Tahap 4 (mode kalibrasi slider): Connected components 8-tetangga & ekstraksi statistik warna."""
    h, w = clean_mask_u8.shape[:2]
    total_frame_pixels = max(1, h * w)
    min_region_area = max(60, int(0.0015 * total_frame_pixels))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask_u8, connectivity=8)

    filtered_mask = np.zeros_like(clean_mask_u8)
    valid_areas: list[int] = []
    largest_bbox: Optional[tuple[int, int, int, int]] = None
    largest_area = 0

    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_region_area:
            continue
        filtered_mask[labels == label_idx] = 255
        valid_areas.append(area)
        if area > largest_area:
            largest_area = area
            x = int(stats[label_idx, cv2.CC_STAT_LEFT])
            y = int(stats[label_idx, cv2.CC_STAT_TOP])
            bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            largest_bbox = (x, y, bw, bh)

    leaf_bool = filtered_mask > 0
    total_leaf_pixels = int(np.count_nonzero(leaf_bool))
    leaf_detected = total_leaf_pixels >= max(250, int(0.008 * total_frame_pixels))

    solidity = 0.0
    if total_leaf_pixels > 0:
        contours, _ = cv2.findContours(filtered_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            contour_area = float(cv2.contourArea(largest_contour))
            hull = cv2.convexHull(largest_contour)
            hull_area = float(cv2.contourArea(hull))
            if hull_area > 0:
                solidity = round(min(1.0, contour_area / hull_area), 4)

    if total_leaf_pixels > 0:
        g_pixels = int(np.count_nonzero(leaf_bool & green_mask))
        y_pixels = int(np.count_nonzero(leaf_bool & yellow_mask & ~green_mask))
        b_pixels = int(np.count_nonzero(leaf_bool & brown_mask & ~green_mask & ~yellow_mask))
        other_pixels = max(0, total_leaf_pixels - g_pixels - y_pixels - b_pixels)

        color_percentages = {
            "hijau": round(100.0 * g_pixels / total_leaf_pixels, 2),
            "kuning": round(100.0 * y_pixels / total_leaf_pixels, 2),
            "cokelat": round(100.0 * b_pixels / total_leaf_pixels, 2),
            "lainnya": round(100.0 * other_pixels / total_leaf_pixels, 2),
        }
    else:
        color_percentages = {
            "hijau": 0.0,
            "kuning": 0.0,
            "cokelat": 0.0,
            "lainnya": 0.0,
        }

    region_stats = {
        "region_count": float(len(valid_areas)),
        "largest_region_area": float(largest_area),
        "total_leaf_pixels": float(total_leaf_pixels),
        "leaf_coverage_pct": round(100.0 * total_leaf_pixels / total_frame_pixels, 2),
        "solidity": solidity,
    }

    return filtered_mask, color_percentages, region_stats, largest_bbox, leaf_detected


def _classify_by_hsv_rules(
    color_percentages: dict[str, float],
    leaf_detected: bool,
) -> tuple[str, float, dict[str, float]]:
    """Klasifikasi aturan ambang HSV berdasarkan rule_predict (results/02_konfigurasi_baseline.json)."""
    if not leaf_detected:
        return "sehat", 0.0, {"sehat": 0.34, "menguning": 0.33, "kering": 0.33}

    pct_green = float(color_percentages.get("hijau", 0.0)) / 100.0
    pct_yellow = float(color_percentages.get("kuning", 0.0)) / 100.0
    pct_brown = float(color_percentages.get("cokelat", 0.0)) / 100.0

    t_brown = BASELINE_THRESHOLDS["t_brown"]
    t_yellow = BASELINE_THRESHOLDS["t_yellow"]

    r_brown = pct_brown / max(t_brown, 1e-4)
    r_yellow = pct_yellow / max(t_yellow, 1e-4)

    # Aturan identik dengan src/pipeline/rules.py: cokelat diperiksa lebih dulu, lalu kuning, lalu sehat
    if pct_brown >= t_brown:
        predicted = "kering"
        score_kering = max(2.0, 1.5 + r_brown)
        score_menguning = min(score_kering * 0.6, 0.25 + pct_yellow * 1.2)
        score_sehat = min(score_kering * 0.6, 0.2 + pct_green * 0.8)
    elif pct_yellow >= t_yellow:
        predicted = "menguning"
        score_menguning = max(2.0, 1.5 + r_yellow)
        score_kering = min(score_menguning * 0.6, 0.2 + r_brown * 0.8)
        score_sehat = min(score_menguning * 0.6, 0.2 + pct_green * 0.8)
    else:
        predicted = "sehat"
        score_sehat = max(2.0, 1.5 + pct_green * 2.0)
        score_menguning = min(score_sehat * 0.5, 0.1 + r_yellow * 0.7)
        score_kering = min(score_sehat * 0.5, 0.1 + r_brown * 0.7)

    total = score_sehat + score_menguning + score_kering
    probs = {
        "sehat": round(score_sehat / total, 4),
        "menguning": round(score_menguning / total, 4),
        "kering": round(score_kering / total, 4),
    }
    confidence = round(probs[predicted], 4)
    return predicted, confidence, probs


def _build_visualizations(
    bgr_clahe: np.ndarray,
    raw_leaf_mask: np.ndarray,
    filtered_mask: np.ndarray,
    green_mask: np.ndarray,
    yellow_mask: np.ndarray,
    brown_mask: np.ndarray,
    largest_bbox: Optional[tuple[int, int, int, int]],
    include_stages: bool,
) -> tuple[str, dict[str, str]]:
    """Hasilkan citra overlay segmentasi berwarna dan pratinjau tahapan pipeline."""
    leaf_bool = filtered_mask > 0
    zone_canvas = np.zeros_like(bgr_clahe)

    # BGR colors
    zone_canvas[leaf_bool] = (120, 115, 100)  # abu-abu netral untuk lainnya
    zone_canvas[leaf_bool & brown_mask] = (35, 95, 180)  # cokelat/oranye gelap
    zone_canvas[leaf_bool & yellow_mask & ~green_mask] = (45, 200, 240)  # kuning
    zone_canvas[leaf_bool & green_mask] = (75, 185, 55)  # hijau sehat

    overlay = bgr_clahe.copy()
    if np.any(leaf_bool):
        blended = cv2.addWeighted(bgr_clahe, 0.58, zone_canvas, 0.42, 0.0)
        overlay[leaf_bool] = blended[leaf_bool]

        contours, _ = cv2.findContours(filtered_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)

        if largest_bbox is not None:
            x, y, bw, bh = largest_bbox
            cv2.rectangle(overlay, (x, y), (x + bw, y + bh), (34, 197, 94), 2)

    overlay_b64 = encode_image_to_base64(overlay, ext=".jpg", quality=84)
    stages: dict[str, str] = {}

    if include_stages:
        stages = {
            "preprocessed": encode_image_to_base64(_resize_longest_side(bgr_clahe, 320), ext=".jpg", quality=80),
            "leaf_mask": encode_image_to_base64(_resize_longest_side(raw_leaf_mask, 320), ext=".png"),
            "color_zones": encode_image_to_base64(_resize_longest_side(zone_canvas, 320), ext=".jpg", quality=82),
            "region_overlay": encode_image_to_base64(_resize_longest_side(overlay, 320), ext=".jpg", quality=82),
        }

    return overlay_b64, stages


def _run_hsv_param_pipeline(
    bgr_raw: np.ndarray,
    params: dict[str, Any],
    include_stages: bool,
) -> dict[str, Any]:
    """Jalankan pipeline berbasis slider HSV untuk metode baseline_hsv / .pth visualisasi."""
    _, bgr_clahe, hsv_clahe = _preprocess_image(bgr_raw)
    raw_leaf_mask, green_mask, yellow_mask, brown_mask = _segment_leaf_and_zones(hsv_clahe, params)
    clean_mask = _apply_morphology(raw_leaf_mask)
    filtered_mask, color_percentages, region_stats, largest_bbox, leaf_detected = _extract_regions_and_features(
        clean_mask,
        green_mask,
        yellow_mask,
        brown_mask,
    )
    overlay_b64, stages = _build_visualizations(
        bgr_clahe=bgr_clahe,
        raw_leaf_mask=raw_leaf_mask,
        filtered_mask=filtered_mask,
        green_mask=green_mask,
        yellow_mask=yellow_mask,
        brown_mask=brown_mask,
        largest_bbox=largest_bbox,
        include_stages=include_stages,
    )
    return {
        "color_percentages": color_percentages,
        "region_stats": region_stats,
        "leaf_detected": leaf_detected,
        "overlay_b64": overlay_b64,
        "stages": stages,
    }


def _run_classic_bundle_pipeline(
    bgr_raw: np.ndarray,
    cfg: Any,
    bounds: Any,
    include_stages: bool,
) -> dict[str, Any]:
    """Jalankan pipeline resmi src/pipeline dalam 1 lintasan agar 26 fitur identik dengan training."""
    ensure_pipeline_package()
    if settings.WHITE_BALANCE == "whitepatch":
        cfg = dataclasses.replace(cfg, wb="whitepatch")
    from pipeline.config import IMG_SIZE, N_HUE_BINS
    from pipeline.features import _count_abnormal_regions, _hist_names, compute_regions
    from pipeline.io_utils import resize_long_side
    from pipeline.morphology import clean_leaf_mask, clean_zones
    from pipeline.preprocess import preprocess
    from pipeline.segment import leaf_mask, zones

    image = resize_long_side(bgr_raw, IMG_SIZE)
    bgr_clahe = preprocess(image, cfg)
    h, w = bgr_clahe.shape[:2]
    area_img = max(1, h * w)

    raw_leaf_01 = leaf_mask(bgr_clahe, cfg)
    clean_mask_01 = clean_leaf_mask(raw_leaf_01, cfg)
    filtered_mask_01, n_leaf, largest_leaf, solidity = compute_regions(clean_mask_01, cfg, area_img)

    leaf_bool = filtered_mask_01 > 0
    n_pix = int(leaf_bool.sum())
    leaf_detected = n_pix >= max(250, int(0.008 * area_img))

    green, yellow, brown, hsv = zones(bgr_clahe, cfg, bounds)
    green, yellow, brown = clean_zones(green, yellow, brown, cfg)
    green, yellow, brown = green & leaf_bool, yellow & leaf_bool, brown & leaf_bool

    hist_names = _hist_names(cfg)
    feats: dict[str, float] = {"pct_green": 0.0, "pct_yellow": 0.0, "pct_brown": 0.0}
    feats.update({k: 0.0 for k in hist_names})
    if cfg.use_region:
        feats.update(
            {
                "reg_n_leaf": float(n_leaf),
                "reg_largest_leaf": float(largest_leaf),
                "reg_solidity": float(solidity),
                "reg_n_abn": 0.0,
                "reg_largest_abn": 0.0,
            }
        )

    if n_pix >= 100:
        feats["pct_green"] = float(green.sum() / n_pix)
        feats["pct_yellow"] = float(yellow.sum() / n_pix)
        feats["pct_brown"] = float(brown.sum() / n_pix)

        if cfg.space == "hsv" and hsv is not None:
            hue = hsv[..., 0]
            hist = np.bincount((hue[leaf_bool] // 10).astype(int), minlength=N_HUE_BINS)[:N_HUE_BINS]
            feats.update({k: float(hist[i] / n_pix) for i, k in enumerate(hist_names)})
        else:
            for idx, ch in enumerate("rgb"):
                source = bgr_clahe[..., 2 - idx][leaf_bool] // 32
                hist = np.bincount(source.astype(int), minlength=8)[:8]
                feats.update({f"{ch}{i}": float(hist[i] / n_pix) for i in range(8)})

        if cfg.use_region:
            abnormal = ((yellow | brown) & leaf_bool).astype(np.uint8)
            n_abn, largest_abn = _count_abnormal_regions(abnormal, cfg, area_img, n_pix)
            feats["reg_n_abn"] = float(n_abn)
            feats["reg_largest_abn"] = float(largest_abn)

    filtered_mask_255 = (filtered_mask_01 * 255).astype(np.uint8)
    raw_leaf_255 = (raw_leaf_01 * 255).astype(np.uint8)
    largest_bbox, largest_area_px, raw_region_count = _find_largest_bbox(filtered_mask_255)

    if n_pix > 0:
        g_px = int(np.count_nonzero(green))
        y_px = int(np.count_nonzero(yellow))
        b_px = int(np.count_nonzero(brown))
        other_px = max(0, n_pix - g_px - y_px - b_px)
        color_percentages = {
            "hijau": round(100.0 * g_px / n_pix, 2),
            "kuning": round(100.0 * y_px / n_pix, 2),
            "cokelat": round(100.0 * b_px / n_pix, 2),
            "lainnya": round(100.0 * other_px / n_pix, 2),
        }
    else:
        color_percentages = {
            "hijau": 0.0,
            "kuning": 0.0,
            "cokelat": 0.0,
            "lainnya": 0.0,
        }

    region_stats = {
        "region_count": float(n_leaf if cfg.use_region else raw_region_count),
        "largest_region_area": float(largest_area_px),
        "total_leaf_pixels": float(n_pix),
        "leaf_coverage_pct": round(100.0 * n_pix / area_img, 2),
        "solidity": round(float(solidity), 4),
    }

    overlay_b64, stages = _build_visualizations(
        bgr_clahe=bgr_clahe,
        raw_leaf_mask=raw_leaf_255,
        filtered_mask=filtered_mask_255,
        green_mask=green,
        yellow_mask=yellow,
        brown_mask=brown,
        largest_bbox=largest_bbox,
        include_stages=include_stages,
    )

    return {
        "features": feats,
        "color_percentages": color_percentages,
        "region_stats": region_stats,
        "leaf_detected": leaf_detected,
        "overlay_b64": overlay_b64,
        "stages": stages,
    }


def run_classification_pipeline(
    image_bytes: bytes | None = None,
    *,
    image_base64: str | None = None,
    method: str = "random_forest",
    hsv_params: dict[str, Any] | HsvThresholdParams | None = None,
    include_stages: bool = False,
) -> PredictionResponse:
    """Eksekusi pipeline lengkap: praproses, segmentasi HSV, morfologi, fitur region, dan klasifikasi."""
    started = time.perf_counter()

    if image_bytes is not None:
        bgr_raw = decode_image_bytes(image_bytes)
    elif image_base64 is not None:
        bgr_raw = decode_base64_image(image_base64)
    else:
        raise ValueError("Tidak ada data citra yang diberikan.")

    params = _normalize_hsv_params(hsv_params)

    model_loaded = False
    model_filename: Optional[str] = None
    model_notice: Optional[str] = None
    method_used = "baseline_hsv"

    if method == "baseline_hsv":
        vis_data = _run_hsv_param_pipeline(bgr_raw, params, include_stages)
        predicted_class, confidence, class_probs = _classify_by_hsv_rules(
            vis_data["color_percentages"],
            vis_data["leaf_detected"],
        )
        method_used = "baseline_hsv"

    elif method in {"random_forest", "svm_rbf"}:
        joblib_bundle = None
        load_err: Optional[str] = None
        try:
            joblib_bundle = load_joblib_bundle()
        except Exception as exc:
            load_err = str(exc)

        if joblib_bundle is not None and (method != "svm_rbf" or joblib_bundle.svm_model is not None):
            vis_data = _run_classic_bundle_pipeline(
                bgr_raw,
                joblib_bundle.cfg,
                joblib_bundle.bounds,
                include_stages,
            )
            model_loaded = True
            model_filename = joblib_bundle.file_path.name
            if vis_data["leaf_detected"]:
                predicted_class, confidence, class_probs, arch_label = predict_with_sklearn_model(
                    joblib_bundle,
                    method,
                    vis_data["features"],
                )
            else:
                predicted_class, confidence, class_probs = _classify_by_hsv_rules(
                    vis_data["color_percentages"],
                    False,
                )
                arch_label = (
                    type(joblib_bundle.rf_model).__name__
                    if method == "random_forest"
                    else "SVC RBF + StandardScaler"
                )
                model_notice = "Objek daun belum terdeteksi di frame. Arahkan daun ke area latar terang/putih."
            method_used = f"{method} ({arch_label})"
        else:
            vis_data = _run_hsv_param_pipeline(bgr_raw, params, include_stages)
            predicted_class, confidence, class_probs = _classify_by_hsv_rules(
                vis_data["color_percentages"],
                vis_data["leaf_detected"],
            )
            method_used = "baseline_hsv_fallback"
            if load_err:
                model_notice = f"Model .joblib gagal dimuat ({load_err}). Memakai fallback segmentasi HSV."
            elif joblib_bundle is not None and method == "svm_rbf":
                model_notice = "Model SVM RBF tidak tersedia di model_bundle.joblib. Memakai fallback HSV."
            else:
                model_notice = (
                    f"Model '{method}' belum tersedia di folder models/. "
                    "Menjalankan klasifikasi sementara berbasis segmentasi HSV."
                )

    else:
        # method in {"mobilenet", "mobilenet_small", "mobilenet_large"}:
        # coba .pth PyTorch dulu, lalu otomatis fallback ke model_bundle.joblib
        torch_bundle = None
        torch_err: Optional[str] = None
        try:
            torch_bundle = load_classifier_model(method)
        except Exception as exc:
            torch_err = str(exc)

        if torch_bundle is not None:
            vis_data = _run_hsv_param_pipeline(bgr_raw, params, include_stages)
            model_loaded = True
            model_filename = torch_bundle.file_path.name
            method_used = f"{method} ({torch_bundle.arch})"
            if vis_data["leaf_detected"]:
                predicted_class, confidence, class_probs = predict_with_torch_model(torch_bundle, bgr_raw)
            else:
                predicted_class, confidence, class_probs = _classify_by_hsv_rules(
                    vis_data["color_percentages"],
                    False,
                )
                model_notice = "Objek daun belum terdeteksi di frame. Arahkan daun ke area latar terang/putih."
        else:
            joblib_bundle = None
            joblib_err: Optional[str] = None
            try:
                joblib_bundle = load_joblib_bundle()
            except Exception as exc:
                joblib_err = str(exc)

            if joblib_bundle is not None:
                vis_data = _run_classic_bundle_pipeline(
                    bgr_raw,
                    joblib_bundle.cfg,
                    joblib_bundle.bounds,
                    include_stages,
                )
                model_loaded = True
                model_filename = joblib_bundle.file_path.name
                method_used = f"random_forest (fallback dari {method})"
                if vis_data["leaf_detected"]:
                    predicted_class, confidence, class_probs, _ = predict_with_sklearn_model(
                        joblib_bundle,
                        "random_forest",
                        vis_data["features"],
                    )
                    model_notice = (
                        "Model .pth MobileNet tidak tersedia di models/; "
                        f"otomatis memakai Random Forest terlatih dari {joblib_bundle.file_path.name}."
                    )
                else:
                    predicted_class, confidence, class_probs = _classify_by_hsv_rules(
                        vis_data["color_percentages"],
                        False,
                    )
                    model_notice = "Objek daun belum terdeteksi di frame. Arahkan daun ke area latar terang/putih."
            else:
                vis_data = _run_hsv_param_pipeline(bgr_raw, params, include_stages)
                predicted_class, confidence, class_probs = _classify_by_hsv_rules(
                    vis_data["color_percentages"],
                    vis_data["leaf_detected"],
                )
                method_used = "baseline_hsv_fallback"
                err_msg = torch_err or joblib_err
                if err_msg:
                    model_notice = f"Model gagal dimuat ({err_msg}). Memakai fallback segmentasi HSV."
                else:
                    model_notice = (
                        "Model .joblib maupun .pth belum tersedia di folder models/. "
                        "Menjalankan klasifikasi sementara berbasis segmentasi HSV."
                    )

    if not vis_data["leaf_detected"] and model_notice is None:
        model_notice = "Daun belum terdeteksi jelas di frame. Letakkan daun di atas latar terang/putih."

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return PredictionResponse(
        predicted_class=predicted_class,
        confidence=confidence,
        class_probabilities=class_probs,
        color_percentages=vis_data["color_percentages"],
        region_stats=vis_data["region_stats"],
        processing_time_ms=elapsed_ms,
        overlay_image_base64=vis_data["overlay_b64"],
        pipeline_stages=vis_data["stages"],
        leaf_detected=vis_data["leaf_detected"],
        method_requested=method,
        method_used=method_used,
        model_loaded=model_loaded,
        model_filename=model_filename,
        model_notice=model_notice,
    )
