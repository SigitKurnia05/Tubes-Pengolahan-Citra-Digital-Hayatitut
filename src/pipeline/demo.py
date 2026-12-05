"""Utilitas aplikasi demo: satu citra/frame -> label, probabilitas, dan overlay.

Modul ini sengaja dipisahkan dari `features` karena keperluannya berbeda:
notebook mengekstrak fitur untuk **banyak** citra sekaligus (cepat, satu arah),
sedangkan demo memproses **satu frame** secara berulang sambil mempertahankan
citra overlay untuk ditampilkan.

Bundel model (`model_bundle.joblib`) berisi:
    model          : klasifier terlatih (Random Forest)
    feature_names  : urutan nama fitur, WAJIB sama dengan saat pelatihan
    cfg, bounds    : konfigurasi dan batas hue saat pelatihan
    rule           : ambang aturan baseline (bila ada)
    classes        : nama kelas
"""
from __future__ import annotations

import time

import numpy as np

from .config import CLASSES, IMG_SIZE
from .features import analyze
from .io_utils import resize_long_side


def analyze_frame(bgr: np.ndarray, bundle: dict) -> dict:
    """Proses satu frame BGR menjadi keluaran siap tampil.

    Mengembalikan dict:
        label  : nama kelas hasil prediksi
        proba  : dict kelas -> probabilitas
        overlay: citra dengan pewarnaan zona (untuk ditampilkan)
        pct    : persentase piksel hijau/kuning/cokelat
        ms     : waktu proses satu frame (milidetik)

    Catatan penting: urutan fitur diambil dari `bundle["feature_names"]`, bukan
    dari urutan yang dihasilkan `analyze` pada frame ini. Alasannya, model
    dilatih dengan urutan kolom tertentu; kalau urutannya berbeda, prediksi
    menjadi salah tanpa memunculkan galat apa pun.
    """
    start = time.perf_counter()

    image = resize_long_side(bgr, IMG_SIZE)
    cfg, bounds = bundle["cfg"], bundle["bounds"]
    feats, aux = analyze(image, cfg, bounds, vis=True)

    x = np.array([[feats[k] for k in bundle["feature_names"]]])
    model = bundle["model"]
    proba = model.predict_proba(x)[0]
    label = (
        CLASSES[int(np.argmax(proba))]
        if list(model.classes_) == [0, 1, 2]
        else str(model.predict(x)[0])
    )

    return {
        "label": label,
        "proba": dict(zip(CLASSES, map(float, proba))),
        "overlay": aux["overlay"],
        "pct": {k: float(feats[k]) for k in ("pct_green", "pct_yellow", "pct_brown")},
        "ms": (time.perf_counter() - start) * 1000,
    }
