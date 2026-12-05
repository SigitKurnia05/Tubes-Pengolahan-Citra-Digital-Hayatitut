"""TAHAP 2 - Segmentasi (memisahkan daun dari latar, lalu membagi zona warna).

Ada dua pekerjaan berbeda di tahap ini, jangan sampai tertukar:

1. **Memisahkan daun dari latar kanvas putih.** Latar dataset berwarna putih
   polos, jadi latar punya **kroma rendah** (nyaris kelabu) sedangkan daun
   punya kroma tinggi. Kroma = tingkat "keberwarnaan" piksel. Di HSV, kroma
   kira-kira sebanding dengan Saturation; di RGB, kroma dihitung sebagai
   selisih kanal terbesar dan terkecil (max - min).

   Ambangnya tidak dipatok angka tetap, melainkan dicari otomatis dengan
   **metode Otsu**: Otsu memilih ambang yang paling memisahkan dua kelompok
   piksel (latar vs daun) berdasarkan sebaran kromanya. Hasil Otsu lalu
   dijepit ke rentang 25-70 agar tetap masuk akal pada citra yang tidak biasa.

   Piksel gelap (Value < 70) tetap dianggap bagian daun, karena bagian daun
   yang berbayang bisa ikut berkroma rendah.

2. **Membagi daun menjadi zona warna.** Setelah daun terpisah, tiap piksel
   daun digolongkan ke hijau, kuning, atau cokelat memakai batas hue. Ini yang
   membedakan "sehat" (hijau), "menguning" (kuning), dan "kering" (cokelat).

   Piksel gelap (Value < 50) selalu masuk zona cokelat karena daun kering
   memang gelap; memaksanya masuk hijau/kuning justru salah.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import (
    CHROMA_THRESH_HIGH,
    CHROMA_THRESH_LOW,
    DARK_V,
    DARK_V_MASK,
    Bounds,
    Cfg,
)


def leaf_mask(bgr: np.ndarray, cfg: Cfg) -> np.ndarray:
    """Buat masker biner: 1 = piksel daun, 0 = latar.

    Parameter
    ---------
    bgr : citra BGR (sudah melewati tahap 1 bila `cfg.use_pre` aktif).
    cfg : konfigurasi; atribut `space` menentukan cara kroma dihitung.

    Mengembalikan
    -------------
    np.ndarray uint8 berukuran sama, bernilai 0 atau 1.
    """
    if cfg.space == "hsv":
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        chroma, dark = hsv[..., 1], hsv[..., 2] < DARK_V_MASK
    else:
        # Ruang RGB (dipakai ablasi 4): kroma = selisih kanal terbesar dan terkecil.
        mx, mn = bgr.max(axis=2), bgr.min(axis=2)
        chroma, dark = (mx - mn).astype(np.uint8), mx < DARK_V_MASK

    # Otsu mencari ambang pemisah terbaik, lalu dijepit ke rentang yang wajar.
    threshold, _ = cv2.threshold(
        chroma, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold = float(np.clip(threshold, CHROMA_THRESH_LOW, CHROMA_THRESH_HIGH))
    return ((chroma > threshold) | dark).astype(np.uint8)


def zones(x: np.ndarray, cfg: Cfg, bounds: Bounds):
    """Bagi citra menjadi tiga zona warna: hijau, kuning, cokelat.

    Parameter
    ---------
    x : citra BGR (sudah melewati tahap 1).
    cfg : konfigurasi; atribut `space` memilih perhitungan HSV atau RGB.
    bounds : batas hue pemisah zona.

    Mengembalikan
    -------------
    (green, yellow, brown, hsv)
        tiga masker boolean berukuran sama dengan citra,
        dan citra HSV (None bila `cfg.space == "rgb"`).
    """
    if cfg.space == "hsv":
        hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV)
        hue, val = hsv[..., 0], hsv[..., 2]
        dark = val < DARK_V             # terlalu gelap untuk dipercaya warnanya
        valid = ~dark
        green = (hue >= bounds.y_hi) & (hue < bounds.g_hi) & valid
        yellow = (hue >= bounds.b_hi) & (hue < bounds.y_hi) & valid
        # Hue di atas 165 adalah merah yang melingkar; diperlakukan sebagai cokelat.
        brown = (((hue < bounds.b_hi) | (hue >= 165)) & valid) | dark
        return green, yellow, brown, hsv

    # Ruang RGB: dipakai perbandingan R/G, bukan batas hue.
    # Nilai 0,83 dan 1,5 dipilih setara dengan batas hue bawaan (35 dan 20),
    # jadi ablasi 4 tetap memakai "titik potong warna" yang sebanding.
    red = x[..., 2].astype(np.float32)
    grn = x[..., 1].astype(np.float32)
    ratio = red / (grn + 1.0)
    dark = x.max(axis=2) < DARK_V
    valid = ~dark
    green = (ratio < 0.83) & valid
    yellow = (ratio >= 0.83) & (ratio < 1.5) & valid
    brown = ((ratio >= 1.5) & valid) | dark
    return green, yellow, brown, None
