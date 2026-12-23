"""TAHAP 1 - Perbaikan kualitas citra (pra-pemrosesan).

Dua operasi, sesuai proposal:

1. **Gaussian blur 5x5.** Menghaluskan derau (bintik acak) pada citra. Kernel
   5x5 berarti tiap piksel dirata-ratakan dengan tetangganya dalam jendela
   5x5 piksel, dengan bobot mengikuti sebaran Gaussian (piksel terdekat
   lebih berpengaruh). Derau hilang, tepi tetap cukup tajam.

2. **CLAHE pada kanal V.** CLAHE = *Contrast Limited Adaptive Histogram
   Equalization*. Peregangan kontras dilakukan per blok kecil (di sini 8x8
   blok), bukan pada seluruh citra, sehingga bagian yang gelap ikut terang
   tanpa membuat bagian yang sudah terang menjadi jenuh. "Contrast limited"
   berarti penguatan dibatasi (`clipLimit=2.0`) supaya derau tidak ikut
   diperkuat.

   CLAHE dikerjakan pada kanal **Value** di ruang HSV karena kanal itulah yang
   memuat kecerahan. Kalau dikerjakan pada kanal B/G/R satu per satu, warna
   citra bisa bergeser (menjadi kebiruan atau kekuningan).
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import CLAHE_CLIP, CLAHE_TILE, Cfg


def white_patch(bgr: np.ndarray, pct: float = 99.0) -> np.ndarray:
    """Normalisasi white balance cara white-patch.

    Tiap kanal B, G, R dikalikan faktor sehingga persentil ke-`pct` kanal itu
    menjadi 255. Dengan latar kertas putih sebagai acuan, warna cahaya (lampu
    hangat/dingin) yang memberi tint pada latar ikut dikoreksi. Gray-world
    sengaja tidak dipakai: daun didominasi satu warna sehingga asumsi "rata-rata
    = abu-abu" justru menghapus sinyal warna (macro-F1 jatuh ke ~0,33).

    Keterbatasan: bila latar sudah jenuh (terpotong di 255) pada satu kanal,
    faktor koreksi kanal itu tidak dapat dipulihkan.
    """
    x = bgr.astype(np.float32)
    ref = np.percentile(x.reshape(-1, 3), pct, axis=0)
    return np.clip(x * (255.0 / np.maximum(ref, 1.0)), 0, 255).astype(np.uint8)


def preprocess(bgr: np.ndarray, cfg: Cfg) -> np.ndarray:
    """Jalankan tahap 1 pada citra BGR.

    Bila `cfg.use_pre` bernilai False (baseline dan ablasi 1), citra
    dikembalikan apa adanya tanpa diubah sama sekali.

    Parameter
    ---------
    bgr : citra BGR (hasil `read_image`).
    cfg : konfigurasi pipeline; hanya atribut `use_pre` yang berpengaruh di sini.

    Mengembalikan
    -------------
    np.ndarray citra BGR yang sudah dihaluskan dan diperbaiki kontrasnya.
    """
    if getattr(cfg, "wb", "none") == "whitepatch":
        bgr = white_patch(bgr)

    if not cfg.use_pre:
        return bgr

    # Langkah 1: haluskan derau.
    smoothed = cv2.GaussianBlur(bgr, (5, 5), 0)

    # Langkah 2: perbaiki kontras lewat kanal V di ruang HSV.
    hsv = cv2.cvtColor(smoothed, cv2.COLOR_BGR2HSV)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    hsv[..., 2] = clahe.apply(hsv[..., 2])

    # Kembalikan ke BGR supaya tahap berikutnya tetap memakai satu ruang warna.
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
