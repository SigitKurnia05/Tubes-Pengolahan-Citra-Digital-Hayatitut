"""TAHAP 5a - Baseline klasik: aturan ambang HSV (if-else sederhana).

Ini **pembanding**, bukan metode usulan. Baseline sengaja dibuat sederhana
tanpa pra-pemrosesan, tanpa morfologi, dan tanpa region labeling, supaya
menjadi tolok ukur yang jujur: kalau metode usulan hanya sedikit lebih baik
dari baseline yang sesederhana ini, berarti seluruh tahap tambahan itu belum
memberi manfaat.

Cara kerja baseline
-------------------
1. Hitung persentase piksel kuning dan cokelat pada seluruh citra.
2. Terapkan aturan if-else:
       cokelat >= t_brown  -> kering
       kuning  >= t_yellow -> menguning
       selain itu          -> sehat
3. Nilai ambang (t_brown, t_yellow) **dipelajari dari data latih** dengan
   menelusuri kisi nilai dan memilih yang macro-F1-nya terbaik.

Modul ini juga memuat dua fungsi bantu penyetelan yang dipakai notebook 03:
`pct_from_hist` dan `tune_bounds`.
"""
from __future__ import annotations

import numpy as np

from .config import CLASSES, Bounds

# Kisi nilai ambang: 0,01 sampai 0,80 dengan langkah 0,01.
THRESHOLD_GRID = np.round(np.arange(0.01, 0.81, 0.01), 2)


def macro_f1(y_true, y_pred, k: int = 3) -> float:
    """Macro-F1 dihitung sendiri (tanpa sklearn), dari matriks konfusi.

    Mengapa hitung sendiri? Supaya fungsi ini bisa dipanggil berulang kali
    dalam jumlah besar (penyetelan ambang menelusuri 6.400 kombinasi) tanpa
    beban tambahan dari pemanggilan pustaka.

    **Macro-F1** = rata-rata F1 tiap kelas tanpa dibobot jumlah datanya. Metrik
    ini dipilih karena setelah penghapusan duplikat jumlah tiap kelas tidak
    seimbang, sehingga akurasi saja bisa menyesatkan (kelas besar mendominasi).
    """
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    true_positive = np.diag(cm).astype(float)
    precision = true_positive / np.maximum(cm.sum(0), 1)   # kolom = prediksi
    recall = true_positive / np.maximum(cm.sum(1), 1)      # baris = kebenaran
    f1 = np.where(
        precision + recall > 0,
        2 * precision * recall / np.maximum(precision + recall, 1e-12),
        0,
    )
    return float(f1.mean())


def rule_predict(pct_brown, pct_yellow, t_brown: float, t_yellow: float):
    """Terapkan aturan if-else baseline pada sekumpulan citra.

    Aturannya (label mengikuti `CLASSES`: 0 = menguning, 1 = kering, 2 = sehat)::

        jika pct_brown  >= t_brown   -> kering    (1)
        jika pct_yellow >= t_yellow  -> menguning (0)
        selain itu                    -> sehat     (2)

    Urutan pemeriksaan penting: **cokelat diperiksa lebih dulu**. Daun kering
    bisa ikut mengandung piksel kekuningan, jadi kalau kuning diperiksa lebih
    dulu daun kering akan salah masuk kelas menguning.
    """
    return np.where(
        pct_brown >= t_brown, 1, np.where(pct_yellow >= t_yellow, 0, 2)
    )


def rule_fit(pct_brown, pct_yellow, y_true):
    """Cari pasangan ambang (t_brown, t_yellow) terbaik pada data latih.

    Menelusuri seluruh kisi dan memilih macro-F1 tertinggi.

    Mengembalikan (t_brown, t_yellow, macro_f1_terbaik).
    """
    best = (-1.0, 0.1, 0.1)
    for t_brown in THRESHOLD_GRID:
        for t_yellow in THRESHOLD_GRID:
            f1 = macro_f1(y_true, rule_predict(pct_brown, pct_yellow, t_brown, t_yellow))
            if f1 > best[0]:
                best = (f1, float(t_brown), float(t_yellow))
    return best[1], best[2], best[0]


def pct_from_hist(hist, n_dark, n_pix, bounds: Bounds):
    """Hitung persentase zona hijau/kuning/cokelat langsung dari histogram hue.

    Trik ini menghindari ekstraksi fitur ulang untuk setiap kandidat batas hue.
    Dari histogram 180 bin, persentase zona = selisih jumlah kumulatif pada
    batas bin yang bersangkutan. Karena itu notebook 03 bisa menelusuri 36
    kombinasi batas hue dengan cepat.

    Piksel gelap (`n_dark`) selalu dihitung sebagai cokelat, sesuai aturan
    pada modul `leaf.segment.zones`.

    Mengembalikan (green, yellow, brown) berupa array per citra.
    """
    cumulative = np.cumsum(hist, axis=1)
    total = cumulative[:, -1]
    npx = np.maximum(n_pix, 1)
    brown = (cumulative[:, bounds.b_hi - 1] + (total - cumulative[:, 164]) + n_dark) / npx
    yellow = (cumulative[:, bounds.y_hi - 1] - cumulative[:, bounds.b_hi - 1]) / npx
    green = (cumulative[:, bounds.g_hi - 1] - cumulative[:, bounds.y_hi - 1]) / npx
    return green, yellow, brown


def tune_bounds(
    hist,
    n_dark,
    n_pix,
    y_true,
    grid_b=(14, 16, 18, 20, 22, 24),
    grid_y=(30, 32, 34, 36, 38, 40),
):
    """Pilih batas hue terbaik memakai aturan ambang pada data latih.

    Metode usulan memakai batas hue yang sama untuk seluruh konfigurasi, agar
    perbandingan antar-ablasi adil (kalau batas hue disetel ulang per skenario,
    yang terukur bukan lagi pengaruh tahap citra, melainkan pengaruh penyetelan).

    Mengembalikan daftar dict: b_hi, y_hi, t_brown, t_yellow, macro_f1_train.
    """
    results = []
    for b_hi in grid_b:
        for y_hi in grid_y:
            if y_hi <= b_hi:
                continue          # batas kuning harus di atas batas cokelat
            _, pct_yellow, pct_brown = pct_from_hist(
                hist, n_dark, n_pix, Bounds(b_hi, y_hi)
            )
            t_brown, t_yellow, f1 = rule_fit(pct_brown, pct_yellow, y_true)
            results.append(
                {
                    "b_hi": b_hi,
                    "y_hi": y_hi,
                    "t_brown": t_brown,
                    "t_yellow": t_yellow,
                    "macro_f1_train": f1,
                }
            )
    return results
