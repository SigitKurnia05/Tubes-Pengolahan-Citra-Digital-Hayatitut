"""TAHAP 3 - Morphological filtering (membersihkan masker).

Dua operasi berurutan pada masker biner (1 = daun, 0 = latar):

1. **Opening (erosi lalu dilasi), kernel elips 3x3.**
   Erosi menggerus tepi objek; dilasi mengembalikannya. Digabung, opening
   **membuang bintik-bintik kecil** yang bukan daun (derau) tanpa banyak
   mengubah ukuran objek besar. Karena itu kernelnya kecil (3x3) — kalau
   terlalu besar, bagian daun yang tipis bisa ikut terhapus.

2. **Closing (dilasi lalu erosi), kernel elips 5x5.**
   Kebalikan opening: dipakai untuk **menutup lubang-lubang kecil** di dalam
   area daun (misalnya pantulan cahaya yang membuat piksel berlubang).

Kernel berbentuk **elips** (bukan persegi) karena objek daun membulat; elips
menghasilkan tepi yang lebih halus dan lebih menyerupai bentuk asli.
Operasi yang sama juga diterapkan pada tiap zona warna (hijau/kuning/cokelat)
supaya bintik derau warna tidak ikut terhitung sebagai fitur.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import K3, K5, Cfg


def clean_leaf_mask(mask: np.ndarray, cfg: Cfg) -> np.ndarray:
    """Bersihkan masker daun: opening 3x3 lalu closing 5x5.

    Bila `cfg.use_morph` False (baseline dan ablasi 2), masker dikembalikan
    tanpa perubahan.
    """
    if not cfg.use_morph:
        return mask
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, K3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, K5)
    return mask


def clean_zones(green: np.ndarray, yellow: np.ndarray, brown: np.ndarray, cfg: Cfg):
    """Bersihkan ketiga masker zona warna dengan opening 3x3.

    Hanya opening yang dipakai di sini (bukan closing), supaya bintik warna
    kecil benar-benar hilang dan tidak malah menyatu menjadi bercak besar.

    Mengembalikan tiga masker boolean.
    """
    if not cfg.use_morph:
        return green, yellow, brown
    return tuple(
        cv2.morphologyEx(zone.astype(np.uint8), cv2.MORPH_OPEN, K3) > 0
        for zone in (green, yellow, brown)
    )
