"""Pengujian otomatis endpoint FastAPI dan sinkronisasi MobileNetV3 (.pth) & model_bundle.joblib."""

import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402
from services import model_loader  # noqa: E402
from services.classification_service import _run_classic_bundle_pipeline  # noqa: E402
from services.model_loader import (  # noqa: E402
    ensure_pipeline_package,
    load_classifier_model,
    load_joblib_bundle,
    predict_with_torch_model,
)

client = TestClient(app)


def _make_leaf_image_bgr(
    bgr_color: tuple[int, int, int],
    blank: bool = False,
    shape: tuple[int, int] = (300, 400),
) -> np.ndarray:
    """Buat citra uji berlatar putih dengan objek daun berbentuk elips."""
    h, w = shape
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    if not blank:
        cv2.ellipse(
            img,
            (w // 2, h // 2),
            (int(w * 0.275), int(h * 0.193)),
            -15,
            0,
            360,
            bgr_color,
            -1,
        )
    return img


def _encode_png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_and_reload():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "default_hsv_thresholds" in body
    assert body["active_fallback"] == "baseline_hsv"
    assert body["pth_ready"] is True
    assert body["bundle_ready"] is True
    assert body["model_ready"] is True
    assert body["active_model_file"] == "mobilenetv3_small_pcd.pth"
    assert body["active_arch"] == "mobilenet_v3_small"
    assert body["bundle_file"] == "model_bundle.joblib"
    for method in (
        "baseline_hsv",
        "random_forest",
        "svm_rbf",
        "mobilenet",
        "mobilenet_small",
        "mobilenet_large",
    ):
        assert method in body["available_classifiers"]
    assert body["bundle_bounds"] == {"b_hi": 24, "y_hi": 34, "g_hi": 90}
    assert body["baseline_thresholds"] == {"t_brown": 0.06, "t_yellow": 0.03}

    reload_res = client.post("/api/health/reload-model")
    assert reload_res.status_code == 200
    reload_body = reload_res.json()
    assert reload_body["reloaded"] is True
    assert reload_body["model_ready"] is True
    assert reload_body["pth_ready"] is True
    assert reload_body["active_model_file"] == "mobilenetv3_small_pcd.pth"


def test_baseline_hsv_healthy_yellow_and_dried_leaves():
    # BGR: hijau sehat, kuning klorosis, cokelat kering
    cases = [
        ((55, 165, 45), "sehat"),
        ((30, 195, 210), "menguning"),
        ((30, 75, 145), "kering"),
    ]
    for bgr, expected in cases:
        png_bytes = _encode_png_bytes(_make_leaf_image_bgr(bgr))
        res = client.post(
            "/api/predict/image",
            files={"file": ("leaf.png", png_bytes, "image/png")},
            data={
                "method": "baseline_hsv",
                "include_stages": "true",
                "hsv_params": json.dumps(
                    {
                        "s_min": 25,
                        "v_max_bg": 235,
                        "hue_brown": [0, 20],
                        "hue_yellow": [21, 35],
                        "hue_green": [36, 90],
                    }
                ),
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["leaf_detected"] is True
        assert data["predicted_class"] == expected
        assert data["method_used"] == "baseline_hsv"
        assert data["model_loaded"] is False
        assert data["overlay_image_base64"].startswith("data:image/jpeg;base64,")
        assert set(data["pipeline_stages"].keys()) == {
            "preprocessed",
            "leaf_mask",
            "color_zones",
            "region_overlay",
        }
        assert 0.99 <= sum(data["class_probabilities"].values()) <= 1.01


def test_random_forest_and_svm_rbf_with_model_bundle():
    healthy_png = _encode_png_bytes(_make_leaf_image_bgr((55, 165, 45)))
    dried_png = _encode_png_bytes(_make_leaf_image_bgr((30, 75, 145)))

    rf_healthy = client.post(
        "/api/predict/image",
        files={"file": ("healthy.png", healthy_png, "image/png")},
        data={"method": "random_forest", "include_stages": "true"},
    )
    assert rf_healthy.status_code == 200, rf_healthy.text
    rf_data = rf_healthy.json()
    assert rf_data["leaf_detected"] is True
    assert rf_data["model_loaded"] is True
    assert rf_data["model_filename"] == "model_bundle.joblib"
    assert rf_data["method_used"].startswith("random_forest")
    assert rf_data["model_notice"] is None
    assert rf_data["predicted_class"] == "sehat"
    assert 0.99 <= sum(rf_data["class_probabilities"].values()) <= 1.01
    assert set(rf_data["pipeline_stages"].keys()) == {
        "preprocessed",
        "leaf_mask",
        "color_zones",
        "region_overlay",
    }

    rf_dried = client.post(
        "/api/predict/image",
        files={"file": ("dried.png", dried_png, "image/png")},
        data={"method": "random_forest", "include_stages": "false"},
    )
    assert rf_dried.status_code == 200, rf_dried.text
    assert rf_dried.json()["predicted_class"] == "kering"

    svm_res = client.post(
        "/api/predict/image",
        files={"file": ("dried.png", dried_png, "image/png")},
        data={"method": "svm_rbf", "include_stages": "false"},
    )
    assert svm_res.status_code == 200, svm_res.text
    svm_data = svm_res.json()
    assert svm_data["leaf_detected"] is True
    assert svm_data["model_loaded"] is True
    assert svm_data["model_filename"] == "model_bundle.joblib"
    assert svm_data["method_used"].startswith("svm_rbf")
    assert svm_data["model_notice"] is None
    assert svm_data["predicted_class"] in {"sehat", "menguning", "kering"}
    assert 0.99 <= sum(svm_data["class_probabilities"].values()) <= 1.01


def test_classic_pipeline_features_match_src_pipeline_analyze():
    ensure_pipeline_package()
    from pipeline.features import analyze
    from pipeline.io_utils import resize_long_side

    bundle = load_joblib_bundle()
    assert bundle is not None

    img = _make_leaf_image_bgr((55, 165, 45))
    cv2.ellipse(img, (185, 145), (35, 18), 0, 0, 360, (30, 195, 210), -1)

    backend_vis = _run_classic_bundle_pipeline(img, bundle.cfg, bundle.bounds, include_stages=False)
    ref_feats, _ = analyze(resize_long_side(img, 512), bundle.cfg, bundle.bounds, vis=False)

    assert len(bundle.feature_names) == 26
    for name in bundle.feature_names:
        assert abs(backend_vis["features"][name] - float(ref_feats[name])) < 1e-12


def test_mobilenet_small_and_large_endpoints():
    png_bytes = _encode_png_bytes(_make_leaf_image_bgr((55, 165, 45), shape=(600, 800)))
    b64_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

    cases = [
        ("mobilenet", "mobilenetv3_small_pcd.pth", "mobilenet_v3_small"),
        ("mobilenet_small", "mobilenetv3_small_pcd.pth", "mobilenet_v3_small"),
        ("mobilenet_large", "mobilenetv3_large_pcd.pth", "mobilenet_v3_large"),
    ]
    for method, expected_file, expected_arch in cases:
        res = client.post(
            "/api/predict/image",
            files={"file": ("leaf.png", png_bytes, "image/png")},
            data={"method": method, "include_stages": "true"},
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["leaf_detected"] is True
        assert data["model_loaded"] is True
        assert data["model_filename"] == expected_file
        assert expected_arch in data["method_used"]
        assert data["model_notice"] is None
        assert data["predicted_class"] in {"sehat", "menguning", "kering"}
        assert 0.99 <= sum(data["class_probabilities"].values()) <= 1.01
        assert set(data["pipeline_stages"].keys()) == {
            "preprocessed",
            "leaf_mask",
            "color_zones",
            "region_overlay",
        }

        frame_res = client.post(
            "/api/predict/frame",
            json={"image_base64": b64_url, "method": method, "include_stages": False},
        )
        assert frame_res.status_code == 200, frame_res.text
        frame_data = frame_res.json()
        assert frame_data["model_loaded"] is True
        assert frame_data["model_filename"] == expected_file
        assert frame_data["model_notice"] is None
        assert frame_data["pipeline_stages"] == {}


def test_mobilenet_matches_src_pipeline_cnn_prediksi_bgr():
    ensure_pipeline_package()
    from pipeline.cnn import prediksi_bgr
    from pipeline.config import CLASSES, IMG_SIZE
    from pipeline.io_utils import resize_long_side

    # Gunakan citra > 512 px untuk ikut memverifikasi langkah resize_long_side(512)
    img = _make_leaf_image_bgr((55, 165, 45), shape=(768, 1024))
    cv2.ellipse(img, (480, 380), (90, 45), 10, 0, 360, (30, 185, 200), -1)

    for method, expected_file in (
        ("mobilenet_small", "mobilenetv3_small_pcd.pth"),
        ("mobilenet_large", "mobilenetv3_large_pcd.pth"),
    ):
        bundle = load_classifier_model(method)
        assert bundle is not None
        assert bundle.file_path.name == expected_file

        pred_label, pred_conf, pred_probs = predict_with_torch_model(bundle, img)
        ref_idx, ref_proba = prediksi_bgr(
            bundle.model,
            resize_long_side(img, IMG_SIZE),
            ukuran=bundle.input_size,
        )

        assert pred_label == CLASSES[ref_idx]
        assert abs(pred_conf - round(float(ref_proba[ref_idx]), 4)) < 1e-5
        for idx, cls_name in enumerate(CLASSES):
            assert abs(pred_probs[cls_name] - round(float(ref_proba[idx]), 4)) < 1e-5


def test_mobilenet_falls_back_to_model_bundle_when_pth_absent(monkeypatch):
    model_loader._TORCH_CACHE.clear()
    monkeypatch.setattr(model_loader, "_discover_pth_files", lambda: [])

    png_bytes = _encode_png_bytes(_make_leaf_image_bgr((55, 165, 45)))
    res = client.post(
        "/api/predict/image",
        files={"file": ("leaf.png", png_bytes, "image/png")},
        data={"method": "mobilenet", "include_stages": "false"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["leaf_detected"] is True
    assert data["model_loaded"] is True
    assert data["model_filename"] == "model_bundle.joblib"
    assert "random_forest" in data["method_used"]
    assert data["predicted_class"] == "sehat"
    assert data["model_notice"] is not None


def test_predict_rgba_png_with_transparent_background():
    bgra = np.zeros((300, 400, 4), dtype=np.uint8)
    cv2.ellipse(bgra, (200, 150), (110, 58), 0, 0, 360, (50, 170, 45, 255), -1)
    png_bytes = _encode_png_bytes(bgra)

    res = client.post(
        "/api/predict/image",
        files={"file": ("rgba_leaf.png", png_bytes, "image/png")},
        data={"method": "random_forest"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["leaf_detected"] is True
    assert data["predicted_class"] == "sehat"


def test_predict_blank_canvas_reports_not_detected():
    png_bytes = _encode_png_bytes(_make_leaf_image_bgr((0, 0, 0), blank=True))
    for method in ("mobilenet", "random_forest", "svm_rbf", "baseline_hsv"):
        res = client.post(
            "/api/predict/image",
            files={"file": ("empty.png", png_bytes, "image/png")},
            data={"method": method},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["leaf_detected"] is False
        assert data["region_stats"]["total_leaf_pixels"] == 0.0


def test_predict_camera_frame_base64():
    png_bytes = _encode_png_bytes(_make_leaf_image_bgr((55, 165, 45)))
    b64_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

    for method in ("mobilenet", "random_forest", "svm_rbf"):
        res = client.post(
            "/api/predict/frame",
            json={
                "image_base64": b64_url,
                "method": method,
                "include_stages": False,
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["leaf_detected"] is True
        assert data["model_loaded"] is True
        assert data["pipeline_stages"] == {}


def test_predict_invalid_inputs_return_400():
    res_empty = client.post(
        "/api/predict/image",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert res_empty.status_code == 400

    res_bad_b64 = client.post(
        "/api/predict/frame",
        json={"image_base64": "not-valid-base64!!!"},
    )
    assert res_bad_b64.status_code == 400
