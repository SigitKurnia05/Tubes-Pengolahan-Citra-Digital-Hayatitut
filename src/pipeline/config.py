"""Konfigurasi dan konstanta pipeline pengolahan citra klasik (dataset AJLCD-2025).

Modul ini adalah **dasar** paket `pipeline`: tidak mengimpor modul `leaf` lain, supaya
tidak pernah terjadi impor melingkar (circular import).

Istilah pengolahan citra yang dipakai
-------------------------------------
* **Ruang warna BGR / HSV.** OpenCV membaca citra sebagai BGR (biru-hijau-merah).
  Segmentasi memakai HSV karena pada HSV rona warna (Hue) terpisah dari
  kecerahan (Value), sehingga warna daun bisa dibedakan dari terang-gelapnya.
  Perhatian: OpenCV menyimpan Hue pada rentang **0-179**, bukan 0-360.
* **Structuring element (kernel).** Bentuk kecil (di sini elips 3x3 dan 5x5)
  yang dipakai operasi morfologi untuk membuka/menutup area pada masker.
* **Ablasi.** Percobaan yang mematikan atau mengganti satu tahap saja, untuk
  melihat seberapa besar sumbangan tahap itu terhadap hasil akhir. Saklar
  `Cfg` di bawah ini justru ada untuk keperluan ablasi tersebut.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2

# ---------------------------------------------------------------------------
# Kelas proyek
# ---------------------------------------------------------------------------
# INDEKS pada daftar ini = label bilangan bulat yang dipakai model:
#     0 = menguning (Cholorosis)
#     1 = kering    (Dried Leaf)
#     2 = sehat     (Healthy)
#
# Urutan ini mengikuti urutan alfabetis folder asli dataset AJLCD-2025
# (Cholorosis < Dried Leaf < Healthy), supaya indeks di kode bisa langsung
# dicocokkan dengan dokumentasi dataset. Mengubah urutan TIDAK mengubah nilai
# macro-F1/akurasi (metrik kebal urutan), tetapi mengubah arti angka pada
# confusion matrix dan berkas hasil - jadi jalankan ulang notebook 01-08.
CLASSES = ["menguning", "kering", "sehat"]

# Nama folder asli di dalam dataset untuk setiap kelas (urutannya mengikuti
# CLASSES). Dataset AJLCD-2025 menulis kelas menguning sebagai "Cholorosis"
# (salah eja dari "Chlorosis"), jadi kedua ejaan diterima.
CLASS_FOLDERS = {
    "menguning": ["Cholorosis", "Chlorosis"],
    "kering": ["Dried Leaf"],
    "sehat": ["Healthy"],
}

# ---------------------------------------------------------------------------
# Ukuran dan jumlah bin
# ---------------------------------------------------------------------------
# Sisi terpanjang citra setelah diperkecil. Dataset asli 1440x1080 piksel;
# diperkecil agar tahap morfologi dan pelabelan region tidak berat.
IMG_SIZE = 512

# Jumlah bin histogram hue. Hue OpenCV 0-179 dibagi 18 bin -> lebar 10 satuan.
N_HUE_BINS = 18

# ---------------------------------------------------------------------------
# Kernel morfologi
# ---------------------------------------------------------------------------
# Elips lebih halus daripada persegi untuk objek daun yang membulat.
K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # opening: buang bintik kecil
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # closing: tutup lubang kecil

# Ambang bawaan saat memisahkan daun dari kanvas putih.
CHROMA_THRESH_LOW = 25    # batas bawah Otsu yang diizinkan untuk kroma
CHROMA_THRESH_HIGH = 70   # batas atas Otsu yang diizinkan untuk kroma
DARK_V = 50               # Value < 50 dianggap piksel gelap (bayangan)
DARK_V_MASK = 70          # Value < 70 dianggap gelap saat memisahkan daun
CLAHE_CLIP = 2.0          # batas penguatan kontras CLAHE
CLAHE_TILE = (8, 8)       # ukuran blok CLAHE


# ---------------------------------------------------------------------------
# Saklar tahap (dipakai untuk baseline dan ablasi)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Cfg:
    """Saklar tahap pipeline.

    Setiap saklar mematikan satu tahap, sehingga kelas ini sekaligus menjadi
    alat ablasi. `frozen=True` membuat objek tidak bisa diubah setelah dibuat
    (aman dipakai berulang dan mudah dilacak).

    Atribut
    -------
    use_pre : bool
        Tahap 1. True = pakai Gaussian blur 5x5 dan CLAHE pada kanal V.
    use_morph : bool
        Tahap 3. True = pakai opening 3x3 lalu closing 5x5 pada masker.
    use_region : bool
        Tahap 4. True = buang region kecil lalu hitung statistik region
        (jumlah region, luas region terbesar, solidity).
    space : str
        Ruang warna untuk segmentasi dan fitur: "hsv" (bawaan) atau "rgb"
        (dipakai ablasi 4). Pengaruhnya hanya di tahap segmentasi dan fitur.
    wb : str
        Normalisasi white balance sebelum tahap 1: "none" (bawaan, perilaku
        lama tidak berubah) atau "whitepatch" (tiap kanal diskalakan agar
        persentil ke-99 menjadi 255; mengandalkan latar putih/terang pada
        citra). Dipakai untuk memperbaiki kerentanan pergeseran white balance
        (lihat notebook 05 dan `src/uji_white_patch.py`).
    min_leaf_region_frac : float
        Luas minimum sebuah region daun, dinyatakan sebagai fraksi luas citra.
    min_zone_region_frac : float
        Luas minimum region kuning/cokelat (untuk fitur jumlah bercak).
    """

    use_pre: bool = True
    use_morph: bool = True
    use_region: bool = True
    space: str = "hsv"
    wb: str = "none"
    min_leaf_region_frac: float = 0.005
    min_zone_region_frac: float = 0.002


@dataclass(frozen=True)
class Bounds:
    """Batas hue OpenCV (0-179) yang memisahkan zona warna daun.

    Urutannya: cokelat < b_hi <= kuning < y_hi <= hijau < g_hi.
    Nilai bawaan ini hanya titik awal; notebook 03 menyetelnya memakai data
    latih (fungsi `tune_bounds`).

    Atribut
    -------
    b_hi : int
        Batas atas hue zona cokelat (di atasnya masuk kuning).
    y_hi : int
        Batas atas hue zona kuning (di atasnya masuk hijau).
    g_hi : int
        Batas atas hue zona hijau.
    """

    b_hi: int = 20
    y_hi: int = 35
    g_hi: int = 90


# ---------------------------------------------------------------------------
# Konfigurasi siap pakai: metode usulan, baseline, dan lima skenario ablasi
# ---------------------------------------------------------------------------
# Metode usulan = seluruh tahap 1-5 aktif.
CFG_FULL = Cfg()

# Baseline = aturan ambang HSV sederhana: tanpa pra-pemrosesan, tanpa
# morfologi, tanpa region labeling.
CFG_BASELINE = Cfg(use_pre=False, use_morph=False, use_region=False)

# Lima skenario ablasi (satu tahap dimatikan atau diganti).
CFG_A1 = Cfg(use_pre=False)      # ablasi 1: tanpa pra-pemrosesan
CFG_A2 = Cfg(use_morph=False)    # ablasi 2: tanpa morphological filtering
CFG_A3 = Cfg(use_region=False)   # ablasi 3: tanpa region labeling
CFG_A4 = Cfg(space="rgb")        # ablasi 4: HSV diganti RGB
# Metode usulan + normalisasi white balance white-patch (opsional, perilaku
# bawaan CFG_FULL tidak berubah). Model yang sama dapat dipakai tanpa dilatih ulang.
CFG_FULL_WB = Cfg(wb="whitepatch")
# Ablasi 5 bukan soal Cfg, melainkan mengganti klasifier Random Forest
# dengan SVM RBF (dilakukan di notebook 03 dan 04).

# Nama skenario -> konfigurasi, dipakai notebook 04 supaya tabelnya konsisten.
ABLATION_CONFIGS = {
    "A1_tanpa_pra": CFG_A1,
    "A2_tanpa_morfologi": CFG_A2,
    "A3_tanpa_region": CFG_A3,
    "A4_RGB": CFG_A4,
}

# Benih acak tunggal untuk seluruh proyek. Semua pengacakan (pembagian data,
# validasi silang, model) memakai nilai ini supaya hasil bisa diulang.
SEED = 42
