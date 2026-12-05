"""Ukuran kinerja: klasifikasi (akurasi, macro-F1, F1 per kelas) dan segmentasi (IoU, Dice).

Catatan tentang dua cara menghitung macro-F1
--------------------------------------------
Ada dua fungsi macro-F1 di paket ini, dan keduanya disengaja:

* `rules.macro_f1` — dihitung manual dari matriks konfusi. Dipakai di dalam
  penyetelan ambang yang memanggilnya ribuan kali (`rule_fit` menelusuri 6.400
  kombinasi x 36 batas hue), jadi harus seringan mungkin.
* `metrics.score` — memakai scikit-learn. Dipakai untuk **pelaporan resmi**
  karena juga menghasilkan F1 per kelas yang dicatat di tabel hasil.

Keduanya memberi angka yang sama; yang berbeda hanya keperluan dan beban.
"""
from __future__ import annotations

import numpy as np

from .config import CLASSES

# Aturan interpretasi IoU/Dice (dipakai saat membaca tabel hasil).
IOU_TARGET = 0.85   # target dari proposal


def score(y_true, y_pred) -> dict:
    """Akurasi, macro-F1, dan F1 tiap kelas.

    Parameter
    ---------
    y_true, y_pred : array label bilangan bulat (0 = menguning, 1 = kering, 2 = sehat).

    Mengembalikan
    -------------
    dict dengan kunci: akurasi, macro_F1, F1_sehat, F1_kering, F1_menguning.

    `average=None` berarti F1 dihitung per kelas; `labels=[0, 1, 2]` memastikan
    ketiga kelas selalu muncul walau salah satu tidak ada di data.
    """
    from sklearn.metrics import accuracy_score, f1_score

    per_class = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2])
    result = {
        "akurasi": float(accuracy_score(y_true, y_pred)),
        "macro_F1": float(per_class.mean()),
    }
    result.update(
        {f"F1_{cls}": float(value) for cls, value in zip(CLASSES, per_class)}
    )
    return result


def score_full(y_true, y_pred) -> dict:
    """Seperti :func:`score`, tetapi ditambah precision dan recall per kelas.

    Dipakai notebook 03-06 supaya precision dan recall **tersimpan ke berkas**,
    bukan hanya tercetak di layar. Laporan akhir Bab IV membutuhkan angka ini
    per kelas, dan menyalinnya manual dari output notebook rawan salah ketik.
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    labels = [0, 1, 2]
    result = {
        "akurasi": float(accuracy_score(y_true, y_pred)),
        "macro_F1": float(f1_score(y_true, y_pred, average=None, labels=labels).mean()),
    }
    for name, fn in (("presisi", precision_score), ("recall", recall_score), ("F1", f1_score)):
        values = fn(y_true, y_pred, average=None, labels=labels, zero_division=0)
        result.update(
            {f"{name}_{cls}": float(v) for cls, v in zip(CLASSES, values)}
        )
    return result


def iou_dice(pred: np.ndarray, gt: np.ndarray):
    """IoU dan Dice antara masker prediksi dan masker manual (ground truth).

    * **IoU** (*Intersection over Union*) = luas irisan / luas gabungan.
      Nilai 1 berarti sama persis, 0 berarti tidak bersinggungan.
    * **Dice** (koefisien Sørensen-Dice) = 2 x irisan / jumlah luas keduanya.
      Secara umum Dice sedikit lebih longgar daripada IoU.

    Keduanya dihitung dari piksel bernilai > 0. Bila kedua masker sama-sama
    kosong, hasil dianggap 1.0 (tidak ada perbedaan untuk dipersalahkan).

    Mengembalikan (iou, dice) sebagai float.
    """
    p, g = pred > 0, gt > 0
    intersection = (p & g).sum()
    union = (p | g).sum()
    iou = intersection / union if union else 1.0
    total = p.sum() + g.sum()
    dice = 2 * intersection / total if total else 1.0
    return float(iou), float(dice)
