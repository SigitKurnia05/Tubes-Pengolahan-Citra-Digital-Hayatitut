"""Penentuan jalur proyek dan penataan folder luaran.

Semua notebook dan aplikasi demo memakai modul ini supaya **tidak ada lagi
berkas hasil yang nyasar ke folder data**. Aturan yang dipakai:

    data/raw/          -> dataset mentah (AJLCD-2025), tidak masuk git
    data/processed/    -> data turunan yang MENJADI MASUKAN tahap berikutnya
                          (splits.csv, masking_set/)
    results/           -> luaran terukur (tabel .csv, .json, laporan .md)
    figures/           -> gambar luaran (.png: confusion matrix, kurva)
    models/            -> model terlatih (.joblib)
    reports/           -> laporan siap dibaca manusia per notebook
    app/               -> aplikasi demo kamera

Alasan pemisahan: `data/` berisi *bahan*, `results/` berisi *bukti hasil*.
Kalau keduanya dicampur, mencari berkas hasil menjadi sulit dan mudah tertukar.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Struktur folder proyek (satu-satunya sumber kebenaran)
# ---------------------------------------------------------------------------
# Kunci = nama atribut, nilai = jalur relatif terhadap akar repo.
FOLDER_LAYOUT = {
    "data_raw": "data/raw",
    "data_processed": "data/processed",
    "results": "results",
    "figures": "figures",
    "models": "models",
    "reports": "reports",
    "app": "app",
    "src": "src",
    "notebook": "src/notebook",
}

# Folder yang isinya dibuat notebook 01 dan wajib ikut git (kecil, dan
# merupakan masukan penting tahap berikutnya).
TRACKED_PROCESSED = ("splits.csv", "masking_set")

# Folder pembungkus yang WAJIB ada agar akar repo bisa dikenali.
ROOT_MARKERS = ("data", "src")

# Nama folder kelas di dataset, untuk mengenali folder dataset.
from .config import CLASS_FOLDERS  # noqa: E402  (diletakkan di bawah agar jelas)

_TEACHING_TREE = """\
Struktur proyek (lihat juga README.md)

  data/
    raw/AJLCD-2025/       dataset asli (2,2 GB, tidak diunggah ke GitHub)
    processed/            data turunan yang dipakai notebook berikutnya
      splits.csv            daftar 1.244 citra unik + pembagian train/val/test
      masking_set/          30 citra uji + tempat menyimpan mask manual
  results/                 tabel hasil terukur (.csv, .json)
  figures/                 gambar hasil (.png)
  models/                  model terlatih (.joblib)
  reports/                 laporan ringkas per notebook (.md)
  src/
    pipeline/              paket kode pipeline (satu modul per tahap)
    notebook/              notebook 01 sampai 08, dijalankan berurutan
    tools_buat_mask.py     perkakas pembuat mask manual (untuk IoU segmentasi)
    jalankan_semua.py      menjalankan notebook 01-08 dari baris perintah
    periksa_hasil.py       pemeriksaan kelengkapan hasil tanpa membuka Jupyter
  app/                     aplikasi demo kamera (Gradio)
"""


@dataclass(frozen=True)
class ProjectPaths:
    """Kumpulan jalur penting proyek, sudah dalam bentuk absolut.

    Dibuat lewat :func:`resolve_paths`, bukan langsung, supaya akar repo bisa
    dicari otomatis dari posisi mana pun notebook dijalankan.
    """

    root: Path

    # -- folder ------------------------------------------------------------
    @property
    def data_raw(self) -> Path:
        return self.root / FOLDER_LAYOUT["data_raw"]

    @property
    def data_processed(self) -> Path:
        return self.root / FOLDER_LAYOUT["data_processed"]

    @property
    def results(self) -> Path:
        return self.root / FOLDER_LAYOUT["results"]

    @property
    def figures(self) -> Path:
        return self.root / FOLDER_LAYOUT["figures"]

    @property
    def models(self) -> Path:
        return self.root / FOLDER_LAYOUT["models"]

    @property
    def reports(self) -> Path:
        return self.root / FOLDER_LAYOUT["reports"]

    @property
    def app(self) -> Path:
        return self.root / FOLDER_LAYOUT["app"]

    @property
    def src(self) -> Path:
        return self.root / FOLDER_LAYOUT["src"]

    # -- berkas penting ----------------------------------------------------
    @property
    def splits_csv(self) -> Path:
        """Daftar citra unik beserta pembagiannya (dibuat notebook 01)."""
        return self.data_processed / "splits.csv"

    @property
    def masking_set(self) -> Path:
        """Folder 30 citra uji untuk pengukuran IoU/Dice segmentasi."""
        return self.data_processed / "masking_set"

    @property
    def model_bundle(self) -> Path:
        """Bundel model + konfigurasi untuk aplikasi demo (dibuat notebook 03)."""
        return self.models / "model_bundle.joblib"

    # -- utilitas ----------------------------------------------------------
    @property
    def dataset(self) -> Path:
        """Folder dataset yang benar-benar berisi folder kelas."""
        return find_dataset(self.data_raw)

    def ensure(self) -> "ProjectPaths":
        """Buat semua folder luaran bila belum ada. Mengembalikan objek ini."""
        for key in ("results", "figures", "models", "reports", "data_processed", "app"):
            (self.root / FOLDER_LAYOUT[key]).mkdir(parents=True, exist_ok=True)
        self.data_raw.mkdir(parents=True, exist_ok=True)
        return self

    def describe(self) -> str:
        """Teks struktur folder, siap dicetak di notebook."""
        lines = [f"akar repo : {self.root}",
                 f"dataset   : {self.dataset}",
                 f"luaran    : hasil->{self.results.name}/  gambar->{self.figures.name}/  "
                 f"model->{self.models.name}/  laporan->{self.reports.name}/",
                 ""]
        for key, rel in FOLDER_LAYOUT.items():
            p = self.root / rel
            n = sum(1 for _ in p.rglob("*") if _.is_file()) if p.is_dir() else 0
            lines.append(f"  {'ADA ' if p.is_dir() else 'TIDAK'}  {rel:<20} ({n} berkas)")
        return "\n".join(lines)


def find_repo_root(start: Path | str | None = None) -> Path:
    """Cari akar repo dengan menelusuri folder induk ke atas.

    Akar repo dikenali dari adanya folder `data/` dan `src/` bersamaan. Cara ini
    membuat notebook bisa dijalankan dari mana saja tanpa mengubah kode.
    """
    here = Path(start).resolve() if start else Path.cwd().resolve()
    for cand in [here, *here.parents]:
        if all((cand / m).is_dir() for m in ROOT_MARKERS):
            return cand
    raise FileNotFoundError(
        f"Akar repo tidak ditemukan mulai dari {here}. "
        f"Pastikan folder '{ROOT_MARKERS[0]}/' dan '{ROOT_MARKERS[1]}/' ada."
    )


def find_dataset(raw_root: Path) -> Path:
    """Temukan folder dataset di dalam `data/raw/`.

    Menerima dua bentuk: folder kelas langsung di dalam `data/raw/`, atau
    dibungkus satu folder lagi (misalnya `data/raw/AJLCD-2025/Healthy/...`).
    """
    if not raw_root.is_dir():
        raise FileNotFoundError(
            f"Folder {raw_root} belum ada. Unduh dataset AJLCD-2025 lalu taruh "
            f"folder kelasnya di dalam data/raw/."
        )
    def _has_classes(p: Path) -> bool:
        return any((p / c).is_dir() for cands in CLASS_FOLDERS.values() for c in cands)

    if _has_classes(raw_root):
        return raw_root
    for cand in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        if _has_classes(cand):
            return cand
    raise FileNotFoundError(
        f"Folder kelas (Healthy, Dried Leaf, Cholorosis) tidak ditemukan di {raw_root}."
    )


def resolve_paths(start: Path | str | None = None, ensure: bool = True) -> ProjectPaths:
    """Cari akar repo lalu kembalikan :class:`ProjectPaths` siap pakai."""
    p = ProjectPaths(find_repo_root(start))
    return p.ensure() if ensure else p


# ---------------------------------------------------------------------------
# Baca-tulis JSON kecil (dipakai notebook agar berkas konfigurasi seragam)
# ---------------------------------------------------------------------------
def save_json(path: Path, obj) -> Path:
    """Simpan objek ke JSON dengan indentasi 2 dan huruf non-ASCII apa adanya."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    return path


def load_json(path: Path, default=None):
    """Baca JSON; kembalikan `default` bila berkas belum ada."""
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def structure_doc() -> str:
    """Teks penjelasan struktur folder (dipakai notebook 01 dan README)."""
    return _TEACHING_TREE
