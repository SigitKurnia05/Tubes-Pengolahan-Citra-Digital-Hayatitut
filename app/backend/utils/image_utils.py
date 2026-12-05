"""Utilitas konversi berkas citra dan encoding base64 untuk respons visualisasi."""

import base64
import cv2
import numpy as np


def _composite_rgba_on_white(image: np.ndarray) -> np.ndarray:
    """Gabungkan citra BGRA berkanal alpha ke latar putih agar tidak menghasilkan artefak hitam."""
    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32)
        white_bg = np.full_like(bgr, 255.0)
        blended = bgr * alpha + white_bg * (1.0 - alpha)
        return np.clip(blended, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Dekode bytes unggahan/frame menjadi array citra BGR OpenCV."""
    if not raw_bytes:
        raise ValueError("Berkas citra kosong.")

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Format citra tidak valid atau gagal didekode.")

    return _composite_rgba_on_white(image)


def decode_base64_image(image_base64: str) -> np.ndarray:
    """Dekode string base64 (dengan atau tanpa prefix data URL) menjadi array BGR."""
    if not image_base64 or not image_base64.strip():
        raise ValueError("Data base64 citra kosong.")

    payload = image_base64.strip()
    if "," in payload and payload.startswith("data:"):
        payload = payload.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("String base64 citra tidak valid.") from exc

    return decode_image_bytes(raw_bytes)


def encode_image_to_base64(
    image_array: np.ndarray,
    ext: str = ".jpg",
    quality: int = 85,
    include_prefix: bool = True,
) -> str:
    """Encode array citra BGR/Gray menjadi string base64 (default JPEG cepat untuk live stream)."""
    params: list[int] = []
    normalized_ext = ext.lower()
    if normalized_ext in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        mime = "image/jpeg"
    elif normalized_ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
        mime = "image/webp"
    else:
        normalized_ext = ".png"
        mime = "image/png"

    success, encoded = cv2.imencode(normalized_ext, image_array, params)
    if not success:
        raise RuntimeError("Gagal melakukan encode citra ke base64.")

    b64_str = base64.b64encode(encoded.tobytes()).decode("ascii")
    if include_prefix:
        return f"data:{mime};base64,{b64_str}"
    return b64_str
