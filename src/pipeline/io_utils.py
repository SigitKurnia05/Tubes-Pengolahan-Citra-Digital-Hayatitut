"""Baca-tulis citra dan berkas pembagian data (tahap masukan pipeline).

Modul ini mengurus:
* menyusuri folder dataset dan mendaftar citra per kelas,
* membaca citra dari disk (aman untuk jalur berhuruf non-ASCII),
* memperkecil citra, membuat *difference hash* untuk mendeteksi citra kembar,
* memetakan pekerjaan ke beberapa thread,
* memuat `splits.csv` menjadi daftar citra siap diekstrak fiturnya.

Catatan teknis
--------------
1. `cv2.imread` gagal pada jalur yang memuat huruf non-ASCII di Windows
   (contoh: "Muhammad Fadhilah Akbar"). Karena itu berkas dibaca dengan
   `np.fromfile` lalu diterjemahkan `cv2.imdecode` — cara ini selalu aman.
2. Pembacaan citra memakai *thread* (bukan proses). OpenCV melepas GIL saat
   melakukan operasi citra, jadi beberapa berkas bisa dibaca bersamaan tanpa
   harus menyalin citra antar-proses (hemat memori).
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .config import CLASSES, CLASS_FOLDERS, IMG_SIZE

# Akhiran berkas yang dianggap citra.
IMAGE_EXT = (".png", ".jpg", ".jpeg")


def list_images(root: str | os.PathLike):
    """Daftar pasangan (kelas, jalur berkas) untuk tiga kelas proyek.

    Parameter
    ---------
    root : str | PathLike
        Folder yang berisi folder kelas (`Healthy`, `Dried Leaf`, ...).

    Mengembalikan
    -------------
    list[tuple[str, str]]
        Dua contoh: `[("menguning", ".../Cholorosis_1.png"), ...]`.

    Melempar
    --------
    FileNotFoundError
        Bila salah satu folder kelas tidak ada — lebih baik berhenti daripada
        diam-diam kehilangan satu kelas.
    """
    rows = []
    for cls, candidates in CLASS_FOLDERS.items():
        folder = next(
            (os.path.join(root, c) for c in candidates if os.path.isdir(os.path.join(root, c))),
            None,
        )
        if folder is None:
            raise FileNotFoundError(
                f"Folder kelas '{cls}' tidak ditemukan di {root} (dicoba: {candidates})"
            )
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(IMAGE_EXT):
                rows.append((cls, os.path.join(folder, f)))
    return rows


def resize_long_side(bgr: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Perkecil citra sehingga sisi terpanjangnya menjadi `size` piksel.

    Citra yang sudah lebih kecil TIDAK diperbesar (dibiarkan apa adanya) supaya
    tidak muncul detail palsu hasil interpolasi.

    Interpolasi `INTER_AREA` dipakai saat memperkecil karena paling baik dalam
    merata-ratakan piksel (mengurangi derau alias).
    """
    h, w = bgr.shape[:2]
    scale = size / max(h, w)
    if scale < 1:
        bgr = cv2.resize(
            bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return bgr


def read_image(path: str | os.PathLike, size: int = IMG_SIZE) -> np.ndarray:
    """Baca citra dari disk sebagai BGR, lalu perkecil sisi terpanjang.

    Kanal alpha (PNG RGBA) dibuang oleh `IMREAD_COLOR`, dan citra dikembalikan
    dalam urutan kanal BGR sesuai kebiasaan OpenCV.
    """
    data = np.fromfile(str(path), dtype=np.uint8)     # aman untuk jalur non-ASCII
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Gagal membaca berkas citra: {path}")
    return resize_long_side(bgr, size)


def dhash(bgr: np.ndarray, hash_size: int = 16) -> np.ndarray:
    """Difference hash (256 bit) untuk mendeteksi citra yang sangat mirip.

    Cara kerja: citra diubah ke skala kelabu, diperkecil menjadi
    (hash_size+1) x hash_size, lalu tiap piksel dibandingkan dengan tetangganya
    di sebelah kanan. Hasilnya deretan bit yang tahan terhadap perubahan
    kecerahan kecil — dua citra yang hampir sama akan punya hash yang hampir
    sama pula.

    Dipakai notebook 01 untuk mengelompokkan citra kembar/kembar-hampir
    sehingga mereka tidak terpisah antara data latih dan data uji
    (mencegah kebocoran data).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (gray[:, 1:] > gray[:, :-1]).flatten()


def pmap(fn, items, workers: int = 4):
    """Terapkan `fn` ke setiap item secara paralel memakai thread.

    Dikembalikan berupa `list` biasa supaya hasilnya mudah dipakai lagi
    (misalnya dikonversi ke array NumPy).
    """
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        return list(ex.map(fn, items))


def file_md5(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    """Hitung checksum MD5 dari isi berkas (untuk mendeteksi duplikat persis).

    Dibaca bertahap (potongan 1 MB) supaya berkas besar tidak perlu dimuat
    seluruhnya ke memori. Dua berkas dengan MD5 sama berarti isinya identik.
    """
    import hashlib

    digest = hashlib.md5()
    with open(str(path), "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split(csv_path: str | os.PathLike, data_root: str | os.PathLike, workers: int = 4):
    """Muat `splits.csv` lalu baca citra uniknya.

    Parameter
    ---------
    csv_path : jalur berkas splits.csv (dibuat notebook 01).
    data_root : folder dataset, untuk menggabungkan dengan kolom `path_rel`.
    workers : jumlah thread pembacaan citra.

    Mengembalikan
    -------------
    (df, images, y)
        df     : DataFrame splits.csv
        images : daftar citra BGR sebanyak baris df
        y      : array label bilangan bulat (0/1/2) sesuai urutan `CLASSES`
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    images = pmap(
        read_image, [os.path.join(data_root, p) for p in df.path_rel], workers
    )
    y = df.kelas.map({c: i for i, c in enumerate(CLASSES)}).values
    return df, images, y


def split_index(df):
    """Peta nama bagian -> larik indeks posisi untuk `splits.csv`.

    Mengapa perlu: :func:`load_split` mengembalikan citra sebagai **list**,
    dan list tidak bisa disaring dengan topeng boolean (`images[mask]` akan
    melempar TypeError). Fungsi ini menyiapkan indeks posisi sekali saja,
    sehingga pemanggil cukup menulis::

        idx = split_index(df)
        x_latih = [images[i] for i in idx["train"]]
        y_latih = y[idx["train"]]
    """
    import numpy as _np

    kolom = df.split.values
    return {nama: _np.flatnonzero(kolom == nama) for nama in ("train", "val", "test")}
