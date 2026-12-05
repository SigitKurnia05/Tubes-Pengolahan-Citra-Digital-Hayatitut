"""Latih MobileNetV3 sebagai model pembanding *deep learning* (baris perintah).

Skrip ini menjawab satu pertanyaan: **seberapa baik CNN ringan dibanding
pipeline pengolahan citra klasik pada data yang sama?** Semua setelan
(pembagian data, kelas, benih acak) diambil dari proyek ini, sehingga angkanya
bisa dibandingkan langsung dengan `results/03_hasil_model.csv`.

Pakai
-----
    python src/latih_mobilenetv3.py                    # large + small (bawaan)
    python src/latih_mobilenetv3.py --varian large     # satu varian saja
    python src/latih_mobilenetv3.py --epoch-warmup 2 --epoch-finetune 6

Keluaran (semuanya bernomor 09 supaya tidak menimpa hasil notebook 01-08)
------------------------------------------------------------------------
    results/09_hasil_deep_learning.csv     akurasi + macro-F1 + per kelas
    results/09_riwayat_latih.csv           nilai per epoch (loss, macro-F1 val)
    results/09_biaya_model.csv             jumlah parameter dan MAC
    results/09_konfigurasi_dl.json         setelan pelatihan yang dipakai
    reports/09_deep_learning.md            laporan ringkas siap dibaca
    figures/09_confusion_matrix_*.png      confusion matrix data uji
    figures/09_kurva_latih.png             kurva pelatihan
    models/mobilenetv3_*.pth               bobot terlatih

Catatan: pelatihan berjalan di CPU. Perangkat proyek ini hanya punya 2 GB
memori grafis, sedangkan datasetnya kecil (1.244 citra), jadi CPU sudah cukup
dan hasilnya lebih mudah diulang di mesin lain.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR / "src"))

import pipeline as pl  # noqa: E402

# Berkas hasil skrip ini selalu berawalan "09" agar jelas bukan keluaran
# notebook 01-08, dan tidak saling menimpa.
NOMOR = "09"


def siapkan_lingkungan(thread: int | None):
    """Cari akar repo, siapkan folder luaran, dan batasi jumlah thread CPU."""
    import torch

    paths = pl.resolve_paths(AKAR)
    if thread:
        torch.set_num_threads(int(thread))
    pl.set_seed(pl.SEED)
    return paths, torch


def muat_data(paths):
    """Muat citra dari `splits.csv` lalu pisahkan latih/validasi/uji."""
    if not paths.splits_csv.exists():
        raise FileNotFoundError(
            "data/processed/splits.csv belum ada. Jalankan notebook 01 lebih dulu."
        )
    df, images, y = pl.load_split(paths.splits_csv, paths.dataset, workers=8)
    # `images` adalah list (bukan larik NumPy), jadi disaring lewat indeks posisi.
    idx = pl.split_index(df)
    bagian = {nama: ([images[i] for i in idx[nama]], y[idx[nama]])
              for nama in ("train", "val", "test")}
    return df, bagian


def latih_satu_varian(paths, torch, bagian, varian: str, args) -> dict:
    """Latih satu varian MobileNetV3, evaluasi, simpan bobot + hasilnya."""
    t0 = time.time()
    x_tr, y_tr = bagian["train"]
    x_va, y_va = bagian["val"]
    x_te, y_te = bagian["test"]

    print(f"\n=== MobileNetV3-{varian} ===")
    model = pl.bangun_model(varian, dropout=0.2)
    print("parameter:", json.dumps(pl.jumlah_parameter(model), ensure_ascii=False))
    biaya = pl.hitung_macs(model)
    print(f"MAC: {biaya.get('macs'):,} | FLOPs (=2xMAC): {biaya.get('flops'):,}"
          if biaya.get("macs") else "MAC: tidak terukur")

    loader_tr = pl.buat_loader(x_tr, y_tr, pl.buat_transform(latih=True),
                               batch_size=args.batch, shuffle=True)
    loader_va = pl.buat_loader(x_va, y_va, pl.buat_transform(latih=False),
                               batch_size=args.batch)

    riwayat, _, _ = pl.latih(
        model, loader_tr, loader_va,
        epoch_warmup=args.epoch_warmup,
        epoch_finetune=args.epoch_finetune,
        lr_head=args.lr_head,
        lr_finetune=args.lr_finetune,
        weight_decay=args.weight_decay,
        patience=args.patience,
        device="cpu",
    )
    print(f"selesai latih dalam {time.time()-t0:.0f} detik "
          f"(epoch terbaik {riwayat['epoch_terbaik']}, "
          f"macro-F1 val {riwayat['macro_f1_val_terbaik']:.4f})")

    # Evaluasi memakai jalur transformasi tetap (bukan augmentasi).
    hasil_baris, proba_uji = [], None
    for nama_split, (x, y_true) in (("val", (x_va, y_va)), ("uji", (x_te, y_te))):
        y_true, y_pred, proba = pl.evaluasi(
            model, x, y_true, batch_size=args.batch, device="cpu"
        )
        hasil_baris.append({
            "model": f"MobileNetV3-{varian}", "split": nama_split,
            **pl.score_full(y_true, y_pred),
        })
        if nama_split == "uji":
            proba_uji = (y_true, y_pred, proba)

    keterangan = {
        "varian": varian,
        "seed": pl.SEED,
        "epoch_warmup": args.epoch_warmup,
        "epoch_finetune": args.epoch_finetune,
        "epoch_terbaik": riwayat["epoch_terbaik"],
        "lr_head": args.lr_head,
        "lr_finetune": args.lr_finetune,
        "weight_decay": args.weight_decay,
        "batch": args.batch,
        "optimizer": "AdamW",
        "augmentasi": "RandomResizedCrop 0.85-1.0, flip horizontal, ColorJitter 0.15",
        "bobot_awal": "ImageNet (transfer learning)",
        "metrik_pemilih": "macro-F1 data validasi",
        "jumlah_citra": {k: int(len(v[1])) for k, v in bagian.items()},
    }
    jalur_model = pl.simpan_model(
        paths.models / f"mobilenetv3_{varian}_pcd.pth", model, varian,
        keterangan=keterangan,
    )
    print("bobot:", jalur_model,
          f"({jalur_model.stat().st_size/1e6:.1f} MB) | total {time.time()-t0:.0f} detik")

    return {
        "varian": varian,
        "model": model,
        "hasil": pd.DataFrame(hasil_baris),
        "riwayat": riwayat,
        "biaya": {**pl.jumlah_parameter(model), **biaya},
        "uji": proba_uji,
        "waktu": time.time() - t0,
        "keterangan": keterangan,
    }


def gambar_confusion(hasil, paths):
    """Simpan confusion matrix data uji untuk setiap varian dalam satu gambar."""
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
    import matplotlib.pyplot as plt

    n = len(hasil)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 4.6), squeeze=False)
    for ax, h in zip(axes[0], hasil):
        y_true, y_pred, _ = h["uji"]
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        ConfusionMatrixDisplay(cm, display_labels=pl.CLASSES).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        akurasi = (y_true == y_pred).mean()
        ax.set_title(f"MobileNetV3-{h['varian']}\nakurasi {akurasi:.4f}")
    fig.suptitle("Confusion matrix data uji (baris = kelas sebenarnya)")
    fig.tight_layout()
    return pl.save_figure(fig, f"{NOMOR}_confusion_matrix_deep_learning", paths.figures)


def gambar_kurva(hasil, paths):
    """Kurva loss latih dan macro-F1 validasi per epoch."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for h in hasil:
        ep = h["riwayat"]["epoch"]
        axes[0].plot(ep, h["riwayat"]["loss_latih"], marker="o", ms=3,
                     label=f"MobileNetV3-{h['varian']}")
        axes[1].plot(ep, h["riwayat"]["macro_f1_val"], marker="o", ms=3,
                     label=f"MobileNetV3-{h['varian']}")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss latih")
    axes[0].set_title("Loss pada data latih")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("macro-F1")
    axes[1].set_title("Macro-F1 pada data validasi")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    return pl.save_figure(fig, f"{NOMOR}_kurva_latih", paths.figures)


def tabel_pembanding(paths, hasil_dl: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """Gabungkan hasil pipeline klasik (bila ada) dengan hasil deep learning.

    Semua baris adalah angka data uji, supaya perbandingannya setara: ketiga
    model klasik dan kedua varian MobileNetV3 diuji pada 187 citra yang sama.
    """
    bagian = []
    klasik = paths.results / "03_hasil_model.csv"
    if klasik.exists():
        df = pd.read_csv(klasik)
        df = df[df.split == "uji"][["model", "akurasi", "macro_F1"]].copy()
        df["model"] = df["model"].replace({
            "Metode usulan (RF)": "Usulan: 26 fitur + Random Forest",
            "SVM RBF": "Pembanding klasik: SVM RBF",
        })
        bagian.append(df)
    if hasil_dl is not None and "uji" in set(hasil_dl.split):
        bagian.append(
            hasil_dl[hasil_dl.split == "uji"][["model", "akurasi", "macro_F1"]]
        )
    if not bagian:
        return None
    return pd.concat(bagian, ignore_index=True).reset_index(drop=True)


CATATAN_JUJUR = (
    "Data uji tidak dipakai untuk memilih model maupun menyetel apa pun; pemilihan "
    "memakai macro-F1 data validasi. Augmentasi sengaja ringan karena latar dataset "
    "seragam (kanvas putih).\n\n"
    "Dua hal harus dibaca hati-hati. Pertama, bila salah satu varian mencapai "
    "macro-F1 1,0000 pada data uji, itu bukan bukti keunggulan umum: dataset ini "
    "hanya 187 citra uji dengan latar kanvas putih dan kelas yang ditentukan warna "
    "daun, sehingga memang mudah dipisahkan. Kedua, pemilihan epoch memakai data "
    "validasi (186 citra), dan peringkat pada validasi belum tentu sama dengan "
    "peringkat pada data uji; selisih antar-varian di sini karena itu tidak boleh "
    "disebut berbeda secara meyakinkan.\n\n"
    "Angka pada laporan ini dapat diulang dari berkas bobot yang tersimpan "
    "(`src/periksa_dl.py`), tetapi bisa bergeser sedikit bila jumlah epoch atau "
    "versi PyTorch diubah."
)


def tulis_laporan(paths, tabel_hasil: pd.DataFrame, biaya: pd.DataFrame,
                  setelan: pd.DataFrame, banding: pd.DataFrame | None):
    """Tulis `reports/09_deep_learning.md` dari tabel yang sudah ada.

    Dipisah dari `main` supaya laporan bisa diperbarui tanpa melatih ulang:

        python src/latih_mobilenetv3.py --laporan-saja
    """
    uji = tabel_hasil[tabel_hasil.split == "uji"].reset_index(drop=True)
    ringkas = uji[["model", "akurasi", "macro_F1", "F1_menguning", "F1_kering", "F1_sehat"]]

    bagian = [
        ("Apa yang dikerjakan",
         "MobileNetV3 (varian large dan small) dilatih dengan transfer learning dari "
         "bobot ImageNet pada pembagian data yang sama persis dengan pipeline klasik "
         f"(`splits.csv`, benih {pl.SEED}). Pelatihan dua tahap: pemanasan dengan "
         "backbone dibekukan, lalu fine-tuning seluruh lapisan dengan laju belajar "
         "lebih kecil. Model akhir dipilih dari macro-F1 data validasi."),
        ("Ringkasan hasil data uji", ringkas),
        ("Hasil lengkap validasi dan uji", tabel_hasil),
        ("Biaya model", biaya),
    ]
    if banding is not None:
        bagian.append((
            "Perbandingan dengan pipeline klasik (data uji)",
            banding.sort_values("macro_F1", ascending=False).reset_index(drop=True),
        ))
    bagian += [("Setelan pelatihan", setelan), ("Catatan", CATATAN_JUJUR)]
    pl.write_report(
        f"{NOMOR}_deep_learning",
        f"{NOMOR}. Pembanding deep learning: MobileNetV3 (transfer learning)",
        bagian, paths.reports,
        intro=("Laporan ringkas pelatihan MobileNetV3 sebagai model pembanding. "
               "Dibuat oleh `src/latih_mobilenetv3.py`."),
    )
    return ringkas


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--varian", choices=["large", "small", "keduanya"], default="keduanya")
    p.add_argument("--laporan-saja", action="store_true",
                   help="tulis ulang reports/09 dari results/09_* tanpa melatih")
    p.add_argument("--epoch-warmup", type=int, default=3,
                   help="epoch tahap pemanasan, backbone dibekukan (bawaan 3)")
    p.add_argument("--epoch-finetune", type=int, default=12,
                   help="epoch tahap fine-tuning seluruh lapisan (bawaan 12)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-finetune", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=4,
                   help="berhenti bila macro-F1 validasi tidak membaik selama N epoch")
    p.add_argument("--thread", type=int, default=0,
                   help="jumlah thread CPU (0 = bawaan PyTorch)")
    args = p.parse_args()

    paths, torch = siapkan_lingkungan(args.thread or None)

    if args.laporan_saja:
        tabel = pd.read_csv(paths.results / f"{NOMOR}_hasil_deep_learning.csv")
        biaya_lama = pd.read_csv(paths.results / f"{NOMOR}_biaya_model.csv")
        setelan_lama = pd.DataFrame(
            pl.load_json(paths.results / f"{NOMOR}_konfigurasi_dl.json").get("setelan", [])
        )
        if "varian" in setelan_lama:
            kolom = ["varian", "epoch_terbaik", "batch", "lr_head", "lr_finetune",
                     "weight_decay"]
            setelan_lama = setelan_lama[[k for k in kolom if k in setelan_lama]]
        tulis_laporan(paths, tabel, biaya_lama, setelan_lama,
                      tabel_pembanding(paths, tabel))
        print("laporan ditulis ulang dari hasil yang tersimpan (tanpa melatih).")
        return 0

    print("akar repo :", paths.root)
    print("dataset   :", paths.dataset)
    print("torch     :", torch.__version__, "| thread:", torch.get_num_threads())

    df_split, bagian = muat_data(paths)
    print(f"{len(df_split)} citra unik | latih {len(bagian['train'][1])} | "
          f"validasi {len(bagian['val'][1])} | uji {len(bagian['test'][1])}")

    daftar_varian = ["large", "small"] if args.varian == "keduanya" else [args.varian]
    hasil = [latih_satu_varian(paths, torch, bagian, v, args) for v in daftar_varian]

    # --- simpan tabel ------------------------------------------------------
    tabel_hasil = pd.concat([h["hasil"] for h in hasil], ignore_index=True)
    pl.save_table(tabel_hasil, f"{NOMOR}_hasil_deep_learning", paths.results)

    riwayat = pd.concat([
        pd.DataFrame({
            "model": f"MobileNetV3-{h['varian']}",
            "epoch": h["riwayat"]["epoch"],
            "tahap": h["riwayat"]["tahap"],
            "loss_latih": h["riwayat"]["loss_latih"],
            "macro_F1_val": h["riwayat"]["macro_f1_val"],
            "akurasi_val": h["riwayat"]["akurasi_val"],
            "lr": h["riwayat"]["lr"],
        })
        for h in hasil
    ], ignore_index=True)
    pl.save_table(riwayat, f"{NOMOR}_riwayat_latih", paths.results)

    biaya = pd.DataFrame([{"model": f"MobileNetV3-{h['varian']}", **h["biaya"]}
                          for h in hasil])
    pl.save_table(biaya, f"{NOMOR}_biaya_model", paths.results)

    konfigurasi = {
        "paket_versi": pl.__version__,
        "torch": torch.__version__,
        "seed": pl.SEED,
        "perangkat": "CPU",
        "ukuran_masukan": pl.IMG_SIZE_CNN,
        "setelan": [
            {k: v for k, v in h["keterangan"].items() if k != "varian"} | {"varian": h["varian"]}
            for h in hasil
        ],
        "waktu_latih_detik": {f"MobileNetV3-{h['varian']}": round(h["waktu"], 1) for h in hasil},
        "catatan": "FLOPs = 2 x MAC. Angka uji dihitung sekali, tidak dipakai menyetel apa pun.",
    }
    pl.save_json(paths.results / f"{NOMOR}_konfigurasi_dl.json", konfigurasi)

    # --- gambar ------------------------------------------------------------
    gambar_confusion(hasil, paths)
    gambar_kurva(hasil, paths)

    # --- laporan -----------------------------------------------------------
    banding = tabel_pembanding(paths, tabel_hasil)
    setelan = pd.DataFrame([
        {"varian": h["varian"], "epoch_terbaik": h["keterangan"]["epoch_terbaik"],
         "batch": h["keterangan"]["batch"], "lr_head": h["keterangan"]["lr_head"],
         "lr_finetune": h["keterangan"]["lr_finetune"],
         "weight_decay": h["keterangan"]["weight_decay"]}
        for h in hasil
    ])
    ringkas = tulis_laporan(paths, tabel_hasil, biaya, setelan, banding)

    print()
    print(ringkas.to_string(index=False))
    if banding is not None:
        print()
        print(banding.sort_values("macro_F1", ascending=False).to_string(index=False))
    print()
    print(f"selesai. hasil di {paths.results} | laporan di {paths.reports} | "
          f"bobot di {paths.models}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
