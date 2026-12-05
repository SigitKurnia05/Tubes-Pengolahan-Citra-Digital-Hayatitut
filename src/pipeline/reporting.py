"""Penulisan luaran: tabel (.csv), gambar (.png), dan laporan ringkas (.md).

Tujuan modul ini adalah memastikan setiap notebook menulis hasilnya dengan
cara yang **sama dan mudah ditemukan**:

    results/   tabel angka (.csv) dan ringkasan (.json)
    figures/   gambar (.png)
    reports/   laporan ringkas yang bisa dibaca manusia (.md)

Notebook tidak lagi menulis ke `data/processed/`, karena folder itu untuk
bahan (masukan), bukan bukti hasil.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Penamaan kelas
# ---------------------------------------------------------------------------
# Nama Inggris asli folder dataset, dipakai bila hasil perlu dibandingkan
# dengan dokumentasi dataset AJLCD-2025.
CLASS_EN = {
    "sehat": "Healthy",
    "kering": "Dried Leaf",
    "menguning": "Chlorosis",
}

# Warna tetap per kelas, dipakai gambar agar urutan warna konsisten di seluruh
# laporan (sehat = hijau, kering = cokelat, menguning = kuning).
_CLASS_COLORS = {"sehat": "#2e7d32", "kering": "#8d6e63", "menguning": "#f9a825"}


def class_palette() -> dict:
    """Warna matplotlib/matplotlib-style untuk tiap kelas."""
    return dict(_CLASS_COLORS)


# ---------------------------------------------------------------------------
# Penyimpanan tabel dan gambar
# ---------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, results_dir: Path, index: bool = False) -> Path:
    """Simpan DataFrame ke `results/<name>.csv`.

    Nilai float disimpan apa adanya (tanpa dibulatkan) supaya angka di berkas
    bisa dicocokkan persis dengan keluaran perhitungan.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    if not name.endswith(".csv"):
        name = f"{name}.csv"
    path = results_dir / name
    df.to_csv(path, index=index)
    print(f"  tersimpan: {path}  ({len(df)} baris)")
    return path


def save_figure(fig, name: str, figures_dir: Path, dpi: int = 110) -> Path:
    """Simpan gambar matplotlib ke `figures/<name>.png`."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    if not name.endswith(".png"):
        name = f"{name}.png"
    path = figures_dir / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  gambar    : {path}")
    return path


# ---------------------------------------------------------------------------
# Laporan ringkas (.md)
# ---------------------------------------------------------------------------
def table_to_md(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    """Ubah DataFrame menjadi tabel Markdown.

    Berbeda dari `DataFrame.to_markdown()` yang memerlukan pustaka `tabulate`,
    fungsi ini dibuat sendiri supaya tidak menambah ketergantungan, dan supaya
    format angka bisa diatur (4 desimal) demi keterbacaan laporan.
    """
    cols = list(df.columns)

    def fmt(value) -> str:
        if isinstance(value, float):
            return float_fmt.format(value)
        return str(value)

    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_report(
    name: str,
    title: str,
    sections,
    reports_dir: Path,
    intro: str | None = None,
) -> Path:
    """Tulis laporan Markdown ke `reports/<name>.md`.

    Parameter
    ---------
    name : nama berkas tanpa akhiran (misalnya "02_baseline").
    title : judul laporan.
    sections : daftar pasangan (judul_bagian, isi). `isi` boleh str, DataFrame
        (otomatis dijadikan tabel Markdown), atau daftar keduanya.
    reports_dir : folder tujuan.
    intro : paragraf pembuka opsional (apa yang dilakukan notebook ini).

    Mengembalikan jalur berkas yang ditulis.
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    if not name.endswith(".md"):
        name = f"{name}.md"
    path = reports_dir / name

    lines = [f"# {title}", ""]
    if intro:
        lines += [intro.strip(), ""]

    for heading, body in sections:
        lines += [f"## {heading}", ""]
        if isinstance(body, pd.DataFrame):
            lines += [table_to_md(body), ""]
        elif isinstance(body, (list, tuple)):
            for item in body:
                lines += ([table_to_md(item), ""] if isinstance(item, pd.DataFrame)
                          else [str(item), ""])
        else:
            lines += [str(body).strip(), ""]

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  laporan   : {path}")
    return path
