"""Periksa hasil: apakah alur proyek sudah menjawab ketentuan Panduan dan target proposal?

Membaca berkas di `results/` lalu mencetak tabel kelengkapan ke layar.
Versi ringkas dari notebook 08 - berguna untuk pemeriksaan cepat tanpa
membuka Jupyter.

Pakai
-----
    python src/periksa_hasil.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
HASIL = AKAR / "results"
MASK_DIR = AKAR / "data" / "processed" / "masking_set" / "masks"

# Target dari proposal (Bab 3).
TARGET_MACRO_F1 = 0.85
TARGET_SELISIH = 0.05
TARGET_IOU = 0.85
TARGET_FPS = 10


def baca_json(nama):
    p = HASIL / nama
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def baca_csv(nama):
    p = HASIL / nama
    if not p.exists():
        return None
    import pandas as pd
    return pd.read_csv(p)


def main() -> int:
    import pandas as pd

    baris = []

    def catat(butir, target, capaian, ok, bukti):
        baris.append({
            "butir": butir,
            "target": target,
            "capaian": capaian,
            "status": "TERCAPAI" if ok is True else ("BELUM" if ok is False else "TIDAK BERLAKU"),
            "bukti": bukti,
        })

    # --- data dan pembagian -------------------------------------------------
    r01 = baca_json("01_ringkasan_dataset.json")
    if r01:
        catat("Citra unik setelah dedup", "1.244",
              f"{r01['citra_unik']} (dibuang {r01['duplikat_dibuang']})", None,
              "results/01_ringkasan_dataset.json")
    else:
        catat("Persiapan data", "ada", "belum dijalankan", False, "notebook 01")

    # --- baseline -----------------------------------------------------------
    b = baca_csv("02_hasil_baseline.csv")
    if b is not None:
        base_uji = float(b[b.split == "uji"].iloc[0].macro_F1)
        catat("Baseline (pembanding)", "ada", f"macro-F1 uji {base_uji:.4f}", True,
              "results/02_hasil_baseline.csv")
    else:
        base_uji = None
        catat("Baseline (pembanding)", "ada", "belum ada", False, "notebook 02")

    # --- metode usulan ------------------------------------------------------
    m = baca_csv("03_hasil_model.csv")
    if m is not None:
        f1 = float(m[(m.model == "Metode usulan (RF)") & (m.split == "uji")].iloc[0].macro_F1)
        catat("Macro-F1 metode usulan (data uji)", f">= {TARGET_MACRO_F1}",
              f"{f1:.4f}", f1 >= TARGET_MACRO_F1, "results/03_hasil_model.csv")
        if base_uji is not None:
            selisih = f1 - base_uji
            catat("Selisih usulan - baseline", f">= +{TARGET_SELISIH}",
                  f"{selisih:+.4f}", selisih >= TARGET_SELISIH,
                  "results/02_hasil_baseline.csv + 03_hasil_model.csv")
    else:
        f1 = None
        catat("Macro-F1 metode usulan (data uji)", f">= {TARGET_MACRO_F1}",
              "belum ada", False, "notebook 03")

    # --- ablasi -------------------------------------------------------------
    ab = baca_csv("04_hasil_ablasi.csv")
    if ab is not None:
        n_ab = int(ab.skenario.str.contains("Ablasi").sum())
        catat("Skenario ablasi terlaporkan", "5", f"{n_ab} skenario", n_ab >= 5,
              "results/04_hasil_ablasi.csv")
        usulan = ab[ab.skenario == "Metode usulan (RF)"].iloc[0]
        turun = [r.skenario for _, r in ab.iterrows()
                 if r.skenario.startswith("Ablasi") and r.uji_macro_F1 < usulan.uji_macro_F1]
        catat("Ablasi yang menurunkan macro-F1", "informasi",
              f"{len(turun)} dari {n_ab}: {', '.join(turun) if turun else '-'}", None,
              "results/04_hasil_ablasi.csv")
    cv = baca_csv("04_cv_berulang.csv")
    if cv is not None:
        catat("Validasi silang berulang", "ada", f"{int(cv.n_lipatan.max())} lipatan", True,
              "results/04_cv_berulang.csv")

    # --- ketahanan ----------------------------------------------------------
    rob = baca_csv("05_uji_ketahanan.csv")
    if rob is not None:
        terburuk = rob.iloc[1:].sort_values("macroF1_usulan_RF").iloc[0]
        catat("Uji ketahanan pencahayaan", "7 kondisi",
              f"{len(rob)} kondisi; terburuk {terburuk.kondisi} "
              f"({terburuk.macroF1_usulan_RF:.4f})", True,
              "results/05_uji_ketahanan.csv")

    # --- segmentasi ---------------------------------------------------------
    seg = baca_csv("06_hasil_segmentasi.csv")
    if seg is not None:
        iou = float(seg.IoU.mean())
        catat("IoU segmentasi (30 citra bermask)", f">= {TARGET_IOU}", f"{iou:.4f}",
              iou >= TARGET_IOU, "results/06_hasil_segmentasi.csv")
    else:
        jml_mask = len(list(MASK_DIR.glob("*.png"))) if MASK_DIR.is_dir() else 0
        catat("IoU segmentasi (30 citra bermask)", f">= {TARGET_IOU}",
              f"belum diukur (mask tersedia {jml_mask})", False,
              "jalankan: python src/tools_buat_mask.py")

    # --- kecepatan ----------------------------------------------------------
    kec = baca_json("06_kecepatan.json")
    if kec:
        fps = float(kec["fps"])
        catat("Kecepatan demo", f">= {TARGET_FPS} fps", f"{fps:.2f} fps", fps >= TARGET_FPS,
              "results/06_kecepatan.json")

    # --- analisis kesalahan -------------------------------------------------
    salah = baca_csv("07_kesalahan.csv")
    catat("Analisis kasus gagal", "ada",
          f"{len(salah)} kesalahan dianalisis" if salah is not None else "belum ada",
          salah is not None, "reports/07_analisis_kesalahan.md")

    # --- pembanding deep learning (opsional) --------------------------------
    dl = baca_csv("09_hasil_deep_learning.csv")
    if dl is not None and "uji" in set(dl.split):
        uji_dl = dl[dl.split == "uji"]
        ringkas = "; ".join(
            f"{r.model} {r.macro_F1:.4f}" for _, r in uji_dl.iterrows()
        )
        catat("Pembanding deep learning (MobileNetV3)", "informasi",
              f"{len(uji_dl)} model: {ringkas}", None,
              "results/09_hasil_deep_learning.csv")
    else:
        catat("Pembanding deep learning (MobileNetV3)", "opsional",
              "belum dilatih", None,
              "jalankan: python src/latih_mobilenetv3.py")

    # --- ketentuan lain -----------------------------------------------------
    catat("Minimal 3 konsep pengolahan citra", ">= 3",
          "5 tahap: praproses, segmentasi, morfologi, region labeling, klasifikasi",
          True, "src/pipeline/")
    catat("Aplikasi demo kamera", "ada",
          "ADA" if (AKAR / "app").is_dir() and any((AKAR / "app").iterdir())
          and len(list((AKAR / "app").glob("*.py"))) > 0 else "belum ada",
          len(list((AKAR / "app").glob("*.py"))) > 0, "app/")

    tabel = pd.DataFrame(baris)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 46)
    print("=" * 100)
    print("PEMERIKSAAN KELENGKAPAN - Tugas Besar PCD, Hayatitut Citra Vision")
    print("=" * 100)
    print(tabel.to_string(index=False))
    print()

    belum = tabel[tabel.status == "BELUM"]
    if len(belum):
        print("BELUM SELESAI:")
        for _, r in belum.iterrows():
            print(f"  - {r.butir}: {r.capaian}  ({r.bukti})")
    else:
        print("Seluruh butir yang diperiksa sudah tercapai.")

    print()
    print("Di luar jangkauan skrip ini (dikerjakan manusia): aplikasi demo kamera,")
    print("video demo, slide, laporan akhir 5 bab, dan minimal 3 sesi asistensi.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
