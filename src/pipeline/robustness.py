"""Uji ketahanan: membuat gangguan pencahayaan sintetis pada citra uji.

Sesuai proposal, ketahanan diuji dengan dua jenis gangguan:

1. **Perubahan kecerahan.** Kanal V (Value) dikalikan faktor 0,6 sampai 1,4.
   Faktor < 1 membuat citra lebih gelap, > 1 lebih terang. Ini meniru kamera
   yang menerima cahaya berbeda, tanpa mengubah warna dasar daun.
   Dilakukan di ruang HSV supaya hanya kecerahan yang berubah, bukan rona.

2. **Pergeseran white balance (WB).** Kanal merah dan biru dikalikan dengan
   faktor berlawanan (misalnya R x1,15 dan B x0,85) sehingga citra tampak
   lebih kekuningan atau kebiruan. Ini meniru lampu ruangan yang berbeda
   suhu warnanya. Gangguan ini sengaja diuji karena ambang warna HSV peka
   terhadap pergeseran seperti ini.

Gangguan dibuat sintetis karena dataset hanya menyediakan satu kondisi
pencahayaan (luar ruangan, cahaya matahari alami).
"""
from __future__ import annotations

import cv2
import numpy as np


def perturb(bgr: np.ndarray, kind: str, value):
    """Terapkan salah satu gangguan pencahayaan pada citra BGR.

    Parameter
    ---------
    bgr : citra BGR.
    kind : "brightness" atau "wb".
    value :
        - kind="brightness" -> satu angka, faktor pengali kanal V.
        - kind="wb"         -> pasangan (gain_merah, gain_biru).

    Mengembalikan citra BGR baru (citra masukan tidak diubah).

    Melempar ValueError bila `kind` tidak dikenal — lebih baik gagal jelas
    daripada diam-diam mengembalikan citra tanpa gangguan.
    """
    if kind == "brightness":
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 2] = np.clip(hsv[..., 2] * value, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if kind == "wb":
        gain_red, gain_blue = value
        x = bgr.astype(np.float32)
        x[..., 2] *= gain_red     # kanal R (indeks 2 pada BGR)
        x[..., 0] *= gain_blue    # kanal B (indeks 0 pada BGR)
        return np.clip(x, 0, 255).astype(np.uint8)

    raise ValueError(f"Jenis gangguan tidak dikenal: {kind!r}")


# Skenario baku uji ketahanan, dipakai notebook 05 supaya tabelnya konsisten.
# Format: (label untuk tabel, kind, value)
BRIGHTNESS_LEVELS = (0.6, 0.8, 1.2, 1.4)
WB_SCENARIOS = {
    "WB hangat (R x1.15, B x0.85)": (1.15, 0.85),
    "WB dingin (R x0.85, B x1.15)": (0.85, 1.15),
}


def lighting_scenarios():
    """Daftar skenario gangguan: [(label, kind, value), ...], termasuk kondisi asli."""
    scenarios = [("asli", None, None)]
    scenarios += [(f"V x{level}", "brightness", level) for level in BRIGHTNESS_LEVELS]
    scenarios += [(label, "wb", value) for label, value in WB_SCENARIOS.items()]
    return scenarios
