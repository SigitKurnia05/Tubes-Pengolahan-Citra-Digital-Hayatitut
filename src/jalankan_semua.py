"""Jalankan notebook 01-08 berurutan dari baris perintah.

Dipakai bila ingin menjalankan seluruh alur tanpa membuka VS Code / Jupyter.
Hasil eksekusi disimpan kembali ke berkas .ipynb (termasuk keluarannya).

Pakai
-----
    python src/jalankan_semua.py                  # semua notebook
    python src/jalankan_semua.py --mulai 03       # mulai dari notebook 03
    python src/jalankan_semua.py --hanya 01 02    # hanya notebook tertentu

Prasyarat: paket yang tercantum di requirements.txt sudah terpasang
(termasuk nbformat dan nbclient).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]

# Kernel "pipeline-venv" didefinisikan di <repo>/.jupyter/kernels/pipeline-venv.
# Jupyter tidak mencari folder itu secara otomatis, jadi diberitahu di sini
# supaya seluruh pengaturan tetap berada di dalam repo.
os.environ.setdefault("JUPYTER_PATH", str(AKAR / ".jupyter"))

NB_DIR = AKAR / "src" / "notebook"
KERNEL = "pipeline-venv"
TIMEOUT_PER_SEL = 1800   # 30 menit per sel: cukup untuk notebook ablasi

URUTAN = [
    "01_persiapan_data",
    "02_baseline",
    "03_metode_usulan",
    "04_ablasi",
    "05_uji_ketahanan",
    "06_segmentasi_dan_kecepatan",
    "07_analisis_kesalahan",
    "08_ringkasan_kelengkapan",
]

# Notebook 09 (pembanding deep learning) TIDAK dijalankan secara bawaan:
# butuh PyTorch dan sekitar belasan menit pelatihan di CPU. Ia juga tidak
# menjadi prasyarat notebook lain. Jalankan dengan --dengan-dl atau --hanya 09.
OPSIONAL = ["09_deep_learning"]


def jalankan(nama: str) -> bool:
    """Jalankan satu notebook; kembalikan True bila selesai tanpa galat."""
    import nbformat as nbf
    from nbclient import NotebookClient

    jalur = NB_DIR / f"{nama}.ipynb"
    if not jalur.exists():
        print(f"  berkas tidak ada: {jalur}")
        return False

    nb = nbf.read(str(jalur), as_version=4)
    client = NotebookClient(
        nb,
        timeout=TIMEOUT_PER_SEL,
        kernel_name=KERNEL,
        resources={"metadata": {"path": str(NB_DIR)}},
        allow_errors=False,
    )
    client.execute()
    nbf.write(nb, str(jalur), version=4)
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mulai", default=None, help="mulai dari notebook ini (contoh: 03)")
    p.add_argument("--hanya", nargs="*", default=None, help="jalankan hanya notebook ini")
    p.add_argument("--dengan-dl", action="store_true",
                   help="ikutkan notebook 09 (pembanding MobileNetV3, butuh PyTorch)")
    args = p.parse_args()

    daftar = list(URUTAN)
    if args.hanya:
        daftar = [n for n in URUTAN + OPSIONAL if n.split("_")[0] in set(args.hanya)]
    elif args.mulai:
        awal = next((i for i, n in enumerate(daftar) if n.startswith(args.mulai)), None)
        if awal is None:
            print(f"notebook yang diawali '{args.mulai}' tidak ditemukan")
            return 1
        daftar = daftar[awal:]
        if args.dengan_dl:
            daftar += OPSIONAL
    elif args.dengan_dl:
        daftar += OPSIONAL

    if not (AKAR / "data" / "raw").is_dir():
        print(f"PERINGATAN: {AKAR/'data'/'raw'} belum ada.")
        print("Unduh dataset AJLCD-2025 lalu taruh folder kelasnya di data/raw/.")

    print(f"akar repo : {AKAR}")
    print(f"kernel    : {KERNEL}")
    print(f"notebook  : {', '.join(daftar)}")
    print()

    gagal = []
    for nama in daftar:
        t0 = time.time()
        print(f"[JALAN] {nama} ...", flush=True)
        try:
            jalankan(nama)
            print(f"   selesai dalam {time.time()-t0:.0f} detik", flush=True)
        except Exception as exc:                     # noqa: BLE001
            print(f"   GAGAL: {type(exc).__name__}: {str(exc)[:700]}", flush=True)
            gagal.append(nama)

    print()
    if gagal:
        print(f"selesai dengan {len(gagal)} notebook gagal: {', '.join(gagal)}")
        return 1
    print("seluruh notebook selesai tanpa galat.")
    print(f"hasil ada di: {AKAR/'results'}, {AKAR/'figures'}, {AKAR/'reports'}, {AKAR/'models'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
