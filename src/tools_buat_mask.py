"""Perkakas pembuat mask manual untuk mengukur IoU/Dice segmentasi.

Masker ini adalah *ground truth* yang dibuat manusia: area daun ditandai dengan
kuas, sisanya dianggap latar. Dipakai notebook 06 untuk menilai seberapa tepat
masker hasil pipeline.

Cara pakai
----------
    # lihat bantuan
    python src/tools_buat_mask.py --help

    # buat mask untuk semua citra yang belum punya mask
    python src/tools_buat_mask.py

    # hanya berkas tertentu
    python src/tools_buat_mask.py --berkas Healthy_94.png "Dried Leaf_20.png"

Kontrol di jendela
------------------
    klik-tahan + seret   tandai area daun (kuas hijau)
    roda tetikus         ubah besar kuas
    r                    ganti ke kuas penghapus
    b                    ganti ke kuas penanda
    s                    simpan mask, lalu lanjut ke citra berikutnya
    n                    lanjut tanpa menyimpan
    p                    kembali ke citra sebelumnya
    q                    keluar

Catatan: masker disimpan sebagai PNG 8-bit (0 = latar, 255 = daun) dengan nama
berkas yang sama dengan citranya, di dalam data/processed/masking_set/masks/.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# --- temukan akar repo (folder yang punya data/ dan src/) -------------------
AKAR = Path(__file__).resolve().parents[1]
if not (AKAR / "data").is_dir():
    AKAR = Path.cwd().resolve()
sys.path.insert(0, str(AKAR / "src"))

import pipeline as pl  # noqa: E402

KUNCI_SIMPAN = ord("s")
KUNCI_LEWAT = ord("n")
KUNCI_KEMBALI = ord("p")
KUNCI_KELUAR = ord("q")
KUNCI_HAPUS = ord("r")
KUNCI_TANDAI = ord("b")


def _jalur_mask(paths: pl.ProjectPaths, nama: str) -> Path:
    return paths.masking_set / "masks" / nama


def _muat_mask(paths: pl.ProjectPaths, nama: str, bentuk) -> np.ndarray:
    """Muat mask yang sudah ada, atau buat kosong (kalau belum ada)."""
    jalur = _jalur_mask(paths, nama)
    if jalur.exists():
        mask = cv2.imread(str(jalur), 0)
        if mask is not None:
            return cv2.resize(mask, (bentuk[1], bentuk[0]), interpolation=cv2.INTER_NEAREST)
    return np.zeros(bentuk, np.uint8)


def _simpan_mask(paths: pl.ProjectPaths, nama: str, mask: np.ndarray) -> Path:
    jalur = _jalur_mask(paths, nama)
    jalur.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(jalur), mask)
    return jalur


def _gambar(citra, mask, radius: int, menghapus: bool, info: str):
    """Susun tampilan: citra + garis tepi mask + status."""
    tampil = citra.copy()
    tepi = cv2.morphologyEx((mask > 0).astype(np.uint8), cv2.MORPH_GRADIENT,
                            np.ones((3, 3), np.uint8)) > 0
    tampil[tepi] = (0, 0, 255)                      # garis tepi merah
    # Kuas ditampilkan sebagai lingkaran di posisi awal (diperbarui saat gerak).
    bar = tampil.copy()
    cv2.rectangle(bar, (0, 0), (bar.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(bar, info, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)
    cv2.putText(bar, f"kuas={radius}px ({'hapus' if menghapus else 'tandai'})",
                (bar.shape[1] - 210, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 255) if menghapus else (0, 255, 0), 1, cv2.LINE_AA)
    return bar


def buat_mask(nama_berkas, paths, radius_awal: int = 25) -> int:
    """Buka jendela untuk satu citra. Mengembalikan kode aksi:
    0 = keluar, 1 = lanjut, -1 = mundur.
    """
    gambar_dir = paths.masking_set / "images"
    for nama in nama_berkas:
        citra = cv2.imdecode(np.fromfile(str(gambar_dir / nama), dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        if citra is None:
            print(f"  ! gagal membaca {nama}")
            continue
        H, W = citra.shape[:2]
        mask = _muat_mask(paths, nama, (H, W))

        keadaan = {"radius": radius_awal, "menghapus": False, "gambar": False}
        aksi = {"kode": 1}

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                keadaan["gambar"] = True
            elif event == cv2.EVENT_LBUTTONUP:
                keadaan["gambar"] = False
            if keadaan["gambar"] and (event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN)):
                nilai = 0 if keadaan["menghapus"] else 255
                cv2.circle(mask, (x, y), keadaan["radius"], nilai, -1)
            # roda tetikus mengubah besar kuas
            if event == cv2.EVENT_MOUSEWHEEL:
                keadaan["radius"] = int(np.clip(
                    keadaan["radius"] + (5 if flags > 0 else -5), 3, 180))

        jendela = "Buat mask - s=simpan n=lewati p=kembali r=hapus b=tandai q=keluar"
        cv2.namedWindow(jendela, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(jendela, on_mouse)

        ada = "sudah ada" if _jalur_mask(paths, nama).exists() else "belum ada"
        while True:
            info = f"{nama}  (mask {ada})  -  tutup jendela ini untuk lanjut"
            cv2.imshow(jendela, _gambar(citra, mask, keadaan["radius"],
                                        keadaan["menghapus"], info))
            kunci = cv2.waitKey(20) & 0xFF
            if kunci == KUNCI_KELUAR or kunci == 27:
                aksi["kode"] = 0
                break
            if kunci == KUNCI_SIMPAN:
                jalur = _simpan_mask(paths, nama, mask)
                print(f"  disimpan: {jalur.name}  (daun {int((mask > 0).sum()):,} piksel)")
                aksi["kode"] = 1
                break
            if kunci == KUNCI_LEWAT:
                aksi["kode"] = 1
                break
            if kunci == KUNCI_KEMBALI:
                aksi["kode"] = -1
                break
            if kunci == KUNCI_HAPUS:
                keadaan["menghapus"] = True
            if kunci == KUNCI_TANDAI:
                keadaan["menghapus"] = False
            if cv2.getWindowProperty(jendela, cv2.WND_PROP_VISIBLE) < 1:
                aksi["kode"] = 0
                break

        cv2.destroyWindow(jendela)
        if aksi["kode"] == 0:
            return 0
        if aksi["kode"] == -1:
            return -1
    return 1


def main() -> int:
    p = argparse.ArgumentParser(
        description="Buat mask manual untuk 30 citra uji (dipakai notebook 06).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--berkas", nargs="*", default=None,
                   help="nama berkas tertentu; kosong = semua yang belum punya mask")
    p.add_argument("--ulang", action="store_true",
                   help="kerjakan ulang walau mask sudah ada")
    p.add_argument("--radius", type=int, default=25, help="besar kuas awal (piksel)")
    args = p.parse_args()

    paths = pl.resolve_paths(AKAR)
    gambar_dir = paths.masking_set / "images"
    if not gambar_dir.is_dir():
        print(f"Folder citra tidak ada: {gambar_dir}")
        print("Jalankan notebook 06 lebih dulu (sel pemilihan 30 citra uji).")
        return 1

    semua = sorted(f for f in os.listdir(gambar_dir) if f.lower().endswith(".png"))
    if not semua:
        print(f"Tidak ada citra di {gambar_dir}. Jalankan notebook 06 lebih dulu.")
        return 1

    if args.berkas:
        daftar = [f for f in semua if f in set(args.berkas)]
        hilang = [f for f in args.berkas if f not in set(semua)]
        for f in hilang:
            print(f"  ! tidak ditemukan: {f}")
    elif args.ulang:
        daftar = semua
    else:
        daftar = [f for f in semua if not _jalur_mask(paths, f).exists()]

    if not daftar:
        print("Semua citra sudah punya mask. Pakai --ulang untuk mengerjakan ulang.")
        return 0

    print(f"{len(daftar)} citra akan dimask. Tekan 'q' di jendela untuk keluar.")
    print()
    i = 0
    while 0 <= i < len(daftar):
        kode = buat_mask([daftar[i]], paths, args.radius)
        if kode == 0:
            print("dihentikan sebelum selesai.")
            break
        i += -1 if kode == -1 else 1

    sudah = len([f for f in semua if _jalur_mask(paths, f).exists()])
    print()
    print(f"mask tersedia: {sudah} dari {len(semua)}")
    if sudah == len(semua):
        print("Lengkap. Jalankan ulang notebook 06 untuk menghitung IoU/Dice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
