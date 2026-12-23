"""Paket `leaf` - pipeline pengolahan citra klasik untuk kondisi daun melati.

Paket ini adalah "otak" proyek Tugas Besar Pengolahan Citra Digital
(kelompok Hayatitut Citra Vision). Ia dipakai oleh notebook 01 sampai 06 dan
oleh aplikasi demo, sehingga tidak ada lagi logika yang diduplikasi.

Peta modul (urut sesuai tahap pada proposal)
--------------------------------------------
    config       : konstanta, saklar tahap (Cfg), batas hue (Bounds), SEED
    paths        : penentuan akar repo dan penataan folder luaran
    io_utils     : baca citra, daftar berkas, difference hash, muat splits.csv
    preprocess   : TAHAP 1 - Gaussian blur + CLAHE
    segment      : TAHAP 2 - pemisahan daun dari latar + zona warna
    morphology   : TAHAP 3 - opening 3x3 lalu closing 5x5
    features     : TAHAP 4 - region labeling + ekstraksi 26 fitur
    rules        : TAHAP 5a - baseline aturan ambang HSV + penyetelan batas hue
    metrics      : akurasi, macro-F1, F1/presisi/recall per kelas, IoU, Dice
    robustness   : uji ketahanan pencahayaan (kecerahan dan white balance)
    demo         : pemrosesan satu frame untuk aplikasi kamera
    reporting    : penulisan tabel (.csv) dan laporan ringkas (.md)

Contoh pemakaian singkat
------------------------
    import pipeline as pl

    paths = pl.resolve_paths()                  # cari akar repo + siapkan folder
    df, images, y = pl.load_split(paths.splits_csv, paths.dataset)
    X, names, *_ = pl.feature_matrix(images, pl.CFG_FULL, pl.Bounds(24, 34, 90))
    hasil = pl.score(y, model.predict(X))
"""
from __future__ import annotations

# -- konfigurasi ------------------------------------------------------------
from .config import (
    ABLATION_CONFIGS,
    CLASSES,
    CLASS_FOLDERS,
    CFG_A1,
    CFG_A2,
    CFG_A3,
    CFG_A4,
    CFG_BASELINE,
    CFG_FULL,
    CFG_FULL_WB,
    IMG_SIZE,
    K3,
    K5,
    N_HUE_BINS,
    SEED,
    Bounds,
    Cfg,
)

# -- jalur dan tata letak ---------------------------------------------------
from .paths import (
    FOLDER_LAYOUT,
    ProjectPaths,
    find_dataset,
    find_repo_root,
    load_json,
    resolve_paths,
    save_json,
    structure_doc,
)

# -- masukan ----------------------------------------------------------------
from .io_utils import (
    dhash,
    file_md5,
    list_images,
    load_split,
    pmap,
    read_image,
    resize_long_side,
    split_index,
)

# -- tahap pengolahan citra -------------------------------------------------
from .preprocess import preprocess, white_patch
from .segment import leaf_mask, zones
from .morphology import clean_leaf_mask, clean_zones
from .features import analyze, compute_regions, feature_matrix, render_overlay

# -- klasifikasi dan evaluasi ----------------------------------------------
from .rules import macro_f1, pct_from_hist, rule_fit, rule_predict, tune_bounds
from .metrics import IOU_TARGET, iou_dice, score, score_full
from .robustness import BRIGHTNESS_LEVELS, WB_SCENARIOS, lighting_scenarios, perturb

# -- demo dan pelaporan -----------------------------------------------------
from .demo import analyze_frame
from .reporting import CLASS_EN, class_palette, save_figure, save_table, table_to_md, write_report

# -- pembanding deep learning (opsional) ------------------------------------
# PyTorch adalah ketergantungan TAMBAHAN. Notebook 01-08 dan aplikasi demo
# tidak membutuhkannya, jadi impor di bawah ini tidak boleh menggagalkan paket
# bila PyTorch belum terpasang. Modul `cnn` juga menunda impor torch, sehingga
# aman diimpor sekarang; nama-namanya tetap diekspor agar bisa dipakai sebagai
# `pl.bangun_model(...)`.
from .cnn import (  # noqa: E402
    IMG_SIZE_CNN,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ModelCNN,
    bangun_model,
    buat_loader,
    buat_transform,
    daun_dataset_class,
    evaluasi,
    hitung_macs,
    jumlah_parameter,
    latih,
    makro_f1,
    muat_model,
    prediksi_bgr,
    simpan_model,
    set_seed,
)

# Versi paket: dinaikkan saat isi pipeline berubah, supaya berkas hasil bisa
# dilacak berasal dari kode versi mana.
__version__ = "2.1.0"

# Daftar publik, memudahkan `from leaf import *` dan dokumentasi otomatis.
__all__ = [
    # konfigurasi
    "CLASSES", "CLASS_FOLDERS", "IMG_SIZE", "N_HUE_BINS", "SEED",
    "Cfg", "Bounds", "CFG_FULL", "CFG_FULL_WB", "CFG_BASELINE", "ABLATION_CONFIGS",
    "CFG_A1", "CFG_A2", "CFG_A3", "CFG_A4", "K3", "K5",
    # jalur
    "ProjectPaths", "FOLDER_LAYOUT", "resolve_paths", "find_repo_root",
    "find_dataset", "save_json", "load_json", "structure_doc",
    # masukan
    "list_images", "read_image", "resize_long_side", "dhash", "pmap", "load_split",
    "file_md5", "split_index",
    # tahap 1-4
    "preprocess", "white_patch", "leaf_mask", "zones", "clean_leaf_mask", "clean_zones",
    "analyze", "compute_regions", "feature_matrix", "render_overlay",
    # klasifikasi & evaluasi
    "macro_f1", "rule_predict", "rule_fit", "pct_from_hist", "tune_bounds",
    "score", "score_full", "iou_dice", "IOU_TARGET",
    # ketahanan
    "perturb", "lighting_scenarios", "BRIGHTNESS_LEVELS", "WB_SCENARIOS",
    # demo & laporan
    "analyze_frame", "save_table", "save_figure", "write_report", "table_to_md",
    "class_palette", "CLASS_EN",
    # pembanding deep learning
    "IMG_SIZE_CNN", "IMAGENET_MEAN", "IMAGENET_STD", "ModelCNN",
    "bangun_model", "buat_loader", "buat_transform", "daun_dataset_class", "jumlah_parameter",
    "hitung_macs", "prediksi_bgr", "simpan_model", "muat_model",
    "set_seed", "latih", "evaluasi", "makro_f1",
]
