"""Pemeriksaan keabsahan angka pembanding MobileNetV3 (dijalankan sekali).

Tiga hal yang diperiksa:
1. Angka di results/09_hasil_deep_learning.csv benar-benar bisa diulang dari
   berkas bobot yang tersimpan (bukan angka yang lolos tanpa dihitung).
2. Tidak ada kebocoran: citra kembar/hampir kembar antara data latih dan data uji.
3. Kesalahan model large (yang tidak sempurna) memang ada dan bisa ditunjukkan.

Pakai: .venv/Scripts/python.exe src/periksa_dl.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR / "src"))

import pipeline as pl  # noqa: E402
import cv2  # noqa: E402


def main() -> int:
    paths = pl.resolve_paths(AKAR)
    df, images, y = pl.load_split(paths.splits_csv, paths.dataset, workers=8)
    idx = pl.split_index(df)
    print("1) UJI ULANG DARI BOBOT TERSIMPAN")
    for varian in ("large", "small"):
        jalur = paths.models / f"mobilenetv3_{varian}_pcd.pth"
        m = pl.muat_model(jalur)
        y_true, y_pred, proba = pl.evaluasi(
            m.model, [images[i] for i in idx["test"]], y[idx["test"]]
        )
        akurasi = float((y_true == y_pred).mean())
        f1 = pl.makro_f1(y_true, y_pred)
        salah = int((y_true != y_pred).sum())
        print(f"   {varian:6s} uji: akurasi {akurasi:.6f} | macro-F1 {f1:.6f} | "
              f"salah {salah}/{len(y_true)}")
        if salah:
            print("      label benar -> prediksi (keyakinan):")
            for i in np.flatnonzero(y_true != y_pred):
                print(f"        {pl.CLASSES[y_true[i]]:9s} -> {pl.CLASSES[y_pred[i]]:9s} "
                      f"({proba[i, y_pred[i]]:.3f})  {df[df.split == 'test'].iloc[i].path_rel}")

    print("\n2) KEBOCORAN: jarak dHash terdekat uji -> latih (256 bit)")
    hash_latih = np.array([pl.dhash(images[i]) for i in idx["train"]], dtype=np.uint8)
    jauh = []
    for i in idx["test"]:
        h = pl.dhash(images[i]).astype(np.uint8)
        jarak = int(np.min((hash_latih != h).sum(axis=1)))
        jauh.append((jarak, df.iloc[i].path_rel))
    jarak_semua = np.array([j for j, _ in jauh])
    print(f"   jarak minimum : {jarak_semua.min()}")
    print(f"   median        : {np.median(jarak_semua):.0f}")
    print(f"   uji dengan jarak <= 6 (ambang pengelompokan notebook 01): "
          f"{int((jarak_semua <= 6).sum())} dari {len(jarak_semua)}")
    print(f"   uji dengan jarak <= 20 : {int((jarak_semua <= 20).sum())}")
    dekat = sorted(jauh)[:5]
    print("   5 pasangan terdekat:")
    for jarak, nama in dekat:
        print(f"      jarak {jarak:3d}  {nama}")

    print("\n3) KESULITAN DATA UJI (pembanding: apakah 100% wajar?)")
    # Seberapa mirip citra uji dengan citra validasi? Bila sangat mirip,
    # validasi 100% tidak otomatis berarti model hebat.
    hash_val = np.array([pl.dhash(images[i]) for i in idx["val"]], dtype=np.uint8)
    jarak_v = [int(np.min((hash_val != pl.dhash(images[i]).astype(np.uint8)).sum(axis=1)))
               for i in idx["test"]]
    print(f"   uji -> validasi: median jarak dHash {np.median(jarak_v):.0f}, "
          f"minimum {min(jarak_v)}")
    # Rata-rata warna per kelas: menunjukkan seberapa mudah kelas dipisahkan.
    for kls in range(3):
        pos = idx["test"][y[idx["test"]] == kls]
        mean_bgr = np.mean([cv2.resize(images[i], (64, 64)).reshape(-1, 3).mean(axis=0)
                            for i in pos], axis=0)
        print(f"   kelas {pl.CLASSES[kls]:9s} (n={len(pos):3d}) rata-rata BGR uji: "
              f"({mean_bgr[0]:.0f}, {mean_bgr[1]:.0f}, {mean_bgr[2]:.0f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
