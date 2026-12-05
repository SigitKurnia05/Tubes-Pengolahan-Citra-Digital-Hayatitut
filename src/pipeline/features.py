"""TAHAP 4 - Region labeling dan ekstraksi fitur.

Modul ini menyatukan tahap 1-3 lalu menghitung **26 fitur** per citra. Fitur
inilah yang "dilihat" oleh klasifier.

Apa itu region labeling?
------------------------
Setelah masker dibersihkan, citra masih berupa kumpulan piksel. **Connected
components 8-tetangga** mengelompokkan piksel yang bersentuhan (termasuk
menyentuh lewat sudut) menjadi objek-objek terpisah ("region"). Dari situ kita
tahu berapa banyak region, mana yang terbesar, dan seberapa padat bentuknya.

Fitur yang dihitung (26 buah)
-----------------------------
Warna (3):
  pct_green, pct_yellow, pct_brown
      Persentase piksel daun yang berwarna hijau/kuning/cokelat.
      Ini fitur paling langsung membedakan sehat vs menguning vs kering.

Histogram warna (18):
  hue00 .. hue17
      Sebaran hue daun yang dibagi 18 bin (tiap bin lebar 10 satuan hue).
      Menangkap gradasi warna yang tidak tertangkap oleh 3 persentase di atas.
      Catatan: bila `cfg.space == "rgb"` (ablasi 4), 18 nama ini berubah
      menjadi r0..r7, g0..g7, b0..b7 (histogram 8 bin per kanal RGB).

Bentuk region (5):
  reg_n_leaf          jumlah region daun yang cukup besar
  reg_largest_leaf    luas region terbesar, sebagai fraksi luas citra
  reg_solidity        kepadatan bentuk region terbesar (luas / luas selubung
                      cembung). Nilai mendekati 1 = bentuk padat/membulat;
                      nilai kecil = bentuk berlekuk/bercabang.
  reg_n_abn           jumlah bercak kuning/cokelat yang cukup besar
  reg_largest_abn     luas bercak terbesar, relatif terhadap luas daun

Alasan fitur bentuk dipakai: **sebaran** bercak membedakan dua kondisi yang
warnanya mirip. Daun yang menguning merata (klorosis) berbeda dari daun yang
hanya punya satu bercak lokal.

Mengapa 3 + 18 + 5 = 26 fitur ini bermakna? Warna menangkap kondisi global,
histogram menangkap gradasi, dan bentuk menangkap pola sebarannya.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import N_HUE_BINS, Bounds, Cfg
from .io_utils import pmap
from .morphology import clean_leaf_mask, clean_zones
from .preprocess import preprocess
from .segment import leaf_mask, zones

# Nama fitur untuk kasus ruang RGB (ablasi 4): 8 bin untuk tiap kanal.
RGB_HIST_NAMES = [f"{ch}{i}" for ch in "rgb" for i in range(8)]


def _hist_names(cfg: Cfg):
    """Nama fitur histogram sesuai ruang warna yang dipakai."""
    if cfg.space == "hsv":
        return [f"hue{i:02d}" for i in range(N_HUE_BINS)]
    return list(RGB_HIST_NAMES)


def compute_regions(mask: np.ndarray, cfg: Cfg, area_img: int):
    """Region labeling: buang region kecil, lalu ukur region terbesar.

    Parameter
    ---------
    mask : masker daun uint8 (0/1) hasil tahap 2-3.
    cfg : konfigurasi; `use_region` dan dua ambang `min_*_region_frac` dipakai.
    area_img : luas citra (H x W) untuk mengubah luas menjadi fraksi.

    Mengembalikan
    -------------
    (mask_baru, n_leaf, largest_leaf, solidity)
        mask_baru     : masker setelah region kecil dibuang (bila `use_region`).
        n_leaf        : jumlah region daun yang lolos ambang; 0 bila `use_region` mati.
        largest_leaf  : luas region terbesar / luas citra.
        solidity      : kepadatan bentuk region terbesar.
    """
    if not cfg.use_region:
        return mask, 0, 0.0, 0.0

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [
        i
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= cfg.min_leaf_region_frac * area_img
    ]
    mask = np.isin(labels, keep).astype(np.uint8) if keep else np.zeros_like(mask)

    n_leaf, largest_leaf, solidity = len(keep), 0.0, 0.0
    if keep:
        biggest = max(keep, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        largest_leaf = stats[biggest, cv2.CC_STAT_AREA] / area_img

        # Solidity = luas kontur / luas selubung cembung (convex hull).
        contours, _ = cv2.findContours(
            (labels == biggest).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        contour = max(contours, key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = cv2.contourArea(contour) / hull_area if hull_area > 0 else 0.0
    return mask, n_leaf, largest_leaf, solidity


def _count_abnormal_regions(abnormal: np.ndarray, cfg: Cfg, area_img: int, n_pix: int):
    """Hitung bercak kuning/cokelat yang cukup besar, dan luas bercak terbesar.

    Mengembalikan (n_abn, largest_abn). `largest_abn` dinyatakan sebagai fraksi
    terhadap luas daun (`n_pix`), bukan luas citra, karena yang dibandingkan
    adalah seberapa besar bercak itu menutupi daunnya.
    """
    n, _, stats, _ = cv2.connectedComponentsWithStats(abnormal, connectivity=8)
    areas = [
        stats[i, cv2.CC_STAT_AREA]
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= cfg.min_zone_region_frac * area_img
    ]
    largest = (max(areas) / n_pix) if areas else 0.0
    return float(len(areas)), float(largest)


def analyze(bgr: np.ndarray, cfg: Cfg, bounds: Bounds, vis: bool = False):
    """Jalankan tahap 1 sampai 4 pada satu citra, hasilkan fitur.

    Parameter
    ---------
    bgr : citra BGR.
    cfg : konfigurasi pipeline (saklar tahap + ambang region).
    bounds : batas hue pemisah zona warna.
    vis : bila True, tambahkan citra overlay ke bagian `aux` (dipakai demo).

    Mengembalikan
    -------------
    (features, aux)
        features : dict nama_fitur -> nilai (26 fitur pada metode usulan).
        aux      : dict berisi masker daun, jumlah piksel daun, histogram hue
                   180 bin, jumlah piksel gelap, dan (bila `vis`) citra overlay.
    """
    # --- Tahap 1: perbaikan kualitas citra --------------------------------
    x = preprocess(bgr, cfg)
    H, W = x.shape[:2]
    area_img = H * W

    # --- Tahap 2 dan 3: segmentasi lalu pembersihan morfologi -------------
    mask = leaf_mask(x, cfg)
    mask = clean_leaf_mask(mask, cfg)

    # --- Tahap 4a: region labeling pada masker daun ------------------------
    mask, n_leaf, largest_leaf, solidity = compute_regions(mask, cfg, area_img)

    leaf = mask > 0
    n_pix = int(leaf.sum())

    # --- Tahap 4b: zona warna, dibatasi hanya pada area daun ---------------
    green, yellow, brown, hsv = zones(x, cfg, bounds)
    green, yellow, brown = clean_zones(green, yellow, brown, cfg)
    green, yellow, brown = green & leaf, yellow & leaf, brown & leaf

    aux = {
        "leaf": mask,
        "n_pix": n_pix,
        "hist180": np.zeros(180),
        "n_dark": 0,
    }

    # Bangun dict fitur dengan URUTAN TETAP: persentase -> histogram -> region.
    # Urutan ini menentukan urutan kolom matriks fitur, jadi jangan diubah.
    hist_names = _hist_names(cfg)
    feats = {"pct_green": 0.0, "pct_yellow": 0.0, "pct_brown": 0.0}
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

    # Ambang 100 piksel: citra dengan daun nyaris tak terdeteksi dilewati saja
    # (fitur dibiarkan 0) supaya tidak terjadi pembagian oleh nol.
    if n_pix >= 100:
        feats["pct_green"] = green.sum() / n_pix
        feats["pct_yellow"] = yellow.sum() / n_pix
        feats["pct_brown"] = brown.sum() / n_pix

        if cfg.space == "hsv":
            hue, val = hsv[..., 0], hsv[..., 2]
            dark = val < 50
            # Histogram 180 bin disimpan untuk penyetelan batas hue yang cepat
            # (melihat histogram, bukan menghitung ulang tiap citra).
            aux["hist180"] = np.bincount(hue[leaf & ~dark], minlength=180).astype(np.float64)
            aux["n_dark"] = int((leaf & dark).sum())
            hist = np.bincount((hue[leaf] // 10).astype(int), minlength=N_HUE_BINS)[:N_HUE_BINS]
            feats.update({k: hist[i] / n_pix for i, k in enumerate(hist_names)})
        else:
            # Ruang RGB: histogram 8 bin untuk tiap kanal.
            for idx, ch in enumerate("rgb"):
                source = x[..., 2 - idx][leaf] // 32   # indeks BGR: r=2, g=1, b=0
                hist = np.bincount(source.astype(int), minlength=8)[:8]
                feats.update({f"{ch}{i}": hist[i] / n_pix for i in range(8)})

        if cfg.use_region:
            abnormal = ((yellow | brown) & leaf).astype(np.uint8)
            n_abn, largest_abn = _count_abnormal_regions(abnormal, cfg, area_img, n_pix)
            feats["reg_n_abn"] = n_abn
            feats["reg_largest_abn"] = largest_abn

    if vis:
        aux["overlay"] = render_overlay(x, green, yellow, brown)

    return feats, aux


def render_overlay(
    bgr: np.ndarray,
    green: np.ndarray,
    yellow: np.ndarray,
    brown: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Warnai zona hijau/kuning/cokelat di atas citra asli (untuk demo & QC).

    `alpha` = seberapa besar warna asli dipertahankan. 0,45 berarti warna zona
    ditumpuk 55% di atas citra asli, sehingga daun masih terlihat bentuknya.
    """
    overlay = bgr.copy()
    for zone, color in (
        (green, (0, 200, 0)),      # hijau (BGR)
        (yellow, (0, 230, 230)),   # kuning
        (brown, (30, 60, 180)),    # cokelat
    ):
        overlay[zone] = (
            alpha * overlay[zone] + (1 - alpha) * np.array(color)
        ).astype(np.uint8)
    return overlay


def feature_matrix(images, cfg: Cfg, bounds: Bounds, workers: int = 4):
    """Ekstrak fitur seluruh citra sekaligus.

    Mengembalikan
    -------------
    (X, names, hist180, n_dark, n_pix)
        X        : matriks fitur (jumlah_citra x jumlah_fitur)
        names    : nama fitur, sesuai urutan kolom X
        hist180  : histogram hue 180 bin tiap citra (untuk penyetelan batas hue)
        n_dark   : jumlah piksel gelap daun tiap citra
        n_pix    : jumlah piksel daun tiap citra
    """
    results = pmap(lambda im: analyze(im, cfg, bounds), images, workers)
    names = list(results[0][0].keys())
    X = np.array([[f[k] for k in names] for f, _ in results], dtype=np.float64)
    hist = np.array([a["hist180"] for _, a in results])
    n_dark = np.array([a["n_dark"] for _, a in results])
    n_pix = np.array([a["n_pix"] for _, a in results])
    return X, names, hist, n_dark, n_pix
