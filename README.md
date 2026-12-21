# Deteksi Kondisi Daun Melati (Sehat, Kering, Menguning)

Tugas Besar Pengolahan Citra Digital (IF25-40410), Program Studi Teknik Informatika, Institut Teknologi Sumatera, 2026.

## Tim

**Kelompok:** Hayatitut Citra Vision (Kelas RB)

| No | NIM | Nama | Peran |
|---|---|---|---|
| 1 | 123140033 | Sigit Kurnia Hartawan | Project Lead |
| 2 | 123140031 | Muhammad Romadhon S | Data Engineer & Annotator |
| 3 | 123140003 | Muhammad Fadhilah Akbar | Computer Vision Engineer |
| 4 | 123140068 | Giovan Lado | Evaluation & QA Analyst |
| 5 | 123140072 | Bayu Brigas Novaldi | Application Engineer |

Dosen pengampu: Mohamad Idris, S.Si., M.Sc. (Kelas RB)

- **Topik:** 7 Deteksi kondisi daun tanaman hias atau sayuran
- **Proposal:** [Google Docs](https://docs.google.com/document/d/1Xjy4mrjELiYlMW_zxPInEZwVWHCmU7W0a5cAKL31-zI/edit?usp=sharing) | [PDF (`docs/`)](docs/Proposal%20Tubes%20PCD%202026_2027%20-%20Hayatitut%20Citra%20Vision.pdf)

## Deskripsi

Proyek ini mengklasifikasikan kondisi daun melati (*Jasminum sambac*) ke dalam tiga kelas: **sehat**, **kering**, dan **menguning**, memakai pipeline pengolahan citra klasik. Satu citra daun diproses melalui pra-pemrosesan, segmentasi HSV, morphological filtering, region labeling dengan ekstraksi fitur warna dan bentuk region, lalu klasifikasi.

Kontribusi proyek ada pada pipeline yang transparan dan terukur (termasuk ablasi tiap tahap), bukan pada arsitektur model yang paling canggih.

## Ringkasan hasil (data uji, 187 citra)

Angka di bawah dihasilkan notebook 01-08 dan tersimpan di `results/`. Semua dapat diperiksa ulang dengan menjalankan notebook secara berurutan (benih acak tetap 42).

| Ukuran | Hasil | Target proposal | Status |
|---|---|---|---|
| Macro-F1 metode usulan (Random Forest) | 0,9691 | ≥ 0,85 | tercapai |
| Macro-F1 baseline (aturan ambang HSV) | 0,6645 | - | pembanding |
| Selisih usulan - baseline | +0,3046 | ≥ +0,05 | tercapai |
| Akurasi metode usulan | 0,9733 | - | - |
| Macro-F1 pembanding SVM RBF | 0,9586 | - | - |
| Macro-F1 pembanding MobileNetV3 (notebook 09) | large 0,9534; small 1,0000 (4,2 juta dan 1,5 juta parameter) | - | pembanding deep learning |
| Skenario ablasi terlaporkan | 5 skenario | 5 skenario | tercapai |
| Kecepatan pemrosesan (CPU 12 inti, sisi terpanjang 512 px) | 34,9 fps (28,6 ms/frame) | ≥ 10 fps | tercapai |
| IoU segmentasi (30 citra bermask) | 0,9092 (Dice 0,9518; 27 dari 30 citra ≥ 0,85) | ≥ 0,85 | tercapai |

Catatan penting mengenai ablasi: tiga tahap **tidak menurunkan** macro-F1 ketika dihilangkan pada dataset ini — A1 tanpa pra-pemrosesan (0,9875), A2 tanpa morfologi (0,9754), dan A4 ruang warna RGB (0,9750) semuanya masih di atas metode usulan penuh (0,9691). Sebaliknya A3 tanpa region labeling turun jelas (0,8911) dan A5 penggantian klasifier ke SVM juga turun (0,9586). Semua dilaporkan apa adanya di `results/04_hasil_ablasi.csv` dan dibahas di notebook 04, karena hasil yang tidak sesuai dugaan tetap harus disajikan.

Titik terlemah metode usulan adalah **pergeseran white balance** (`results/05_uji_ketahanan.csv`): macro-F1 turun menjadi 0,2560 pada WB hangat, bahkan lebih rendah daripada baseline. Ini diuji secara sintetis dan dibahas pada notebook 05. Normalisasi white-patch (tanpa melatih ulang model, `src/uji_white_patch.py`, hasil di `results/05b_ketahanan_white_patch.csv`) memulihkan WB dingin dari 0,6070 ke 0,9404, tetapi WB hangat tetap gagal (0,2560 menjadi 0,2901).

## Dataset

Data sekunder dari satu sumber: **Arabian Jasmine Leaf Condition Dataset (AJLCD-2025)**.

- Penulis: Rokonozzaman Ayon dkk.
- Mendeley Data, Versi 1, 21 Juli 2025
- DOI: [10.17632/nwdzwk89zs.1](https://doi.org/10.17632/nwdzwk89zs.1)
- Lisensi: CC BY 4.0

Tiga kelas yang dipakai:

| Indeks label | Kelas proyek | Folder dataset | Berkas | Citra unik |
|---|---|---|---|---|
| 0 | Menguning | `Cholorosis` (ejaan asli) | 699 | 249 |
| 1 | Kering | `Dried Leaf` | 916 | 354 |
| 2 | Sehat | `Healthy` | 955 | 641 |

Indeks label mengikuti urutan alfabetis folder dataset (Cholorosis < Dried Leaf < Healthy), supaya angka di kode bisa langsung dicocokkan dengan dokumentasi dataset. Urutan ini tetap dipakai konsisten di seluruh notebook, berkas hasil, dan label confusion matrix.

Total 2.570 berkas, hanya 1.244 citra unik: 1.326 berkas adalah salinan persis (diperiksa dengan MD5, tidak ada duplikat lintas kelas). Duplikat dibuang **sebelum** pembagian data agar tidak terjadi kebocoran data, dan citra yang sangat mirip (jarak Hamming dHash ≤ 6 dari 256 bit) ditempatkan pada bagian yang sama. Kelas menjadi tidak seimbang setelah dedup, sehingga macro-F1 dipakai sebagai metrik utama.

Data **tidak disertakan** di repositori (2,2 GB). Unduh dari tautan di atas, lalu taruh folder kelasnya di `data/raw/`, sehingga menjadi `data/raw/AJLCD-2025/Healthy/...`.

## Pipeline

| Tahap | Konsep pengolahan citra | Teknik | Modul |
|---|---|---|---|
| 1 | Perbaikan kualitas citra | Resize (sisi terpanjang 512 px), Gaussian blur 5×5, CLAHE kanal V | `src/pipeline/preprocess.py` |
| 2 | Segmentasi | Konversi HSV; threshold Otsu S/V untuk daun vs kanvas; ambang hue untuk zona hijau/kuning/cokelat | `src/pipeline/segment.py` |
| 3 | Morfologi | Opening elips 3×3 lalu closing elips 5×5 | `src/pipeline/morphology.py` |
| 4 | Region labeling & ekstraksi fitur | Connected components 8-tetangga; 26 fitur (3 warna + 18 histogram + 5 bentuk region) | `src/pipeline/features.py` |
| 5 | Klasifikasi | Random Forest (usulan), SVM RBF (pembanding), aturan ambang HSV (baseline) | `src/pipeline/rules.py` |

## Struktur Repositori

```
.
├── data/
│   ├── raw/                 dataset AJLCD-2025 (tidak di-commit)
│   └── processed/
│       ├── splits.csv       daftar 1.244 citra unik + pembagian train/val/test
│       └── masking_set/     mask 30 citra (masks/) untuk IoU; images/ tidak di-commit
├── results/                 tabel dan ringkasan hasil (.csv, .json)
├── figures/                 gambar hasil (.png)
├── models/                  model terlatih (model_bundle.joblib)
├── reports/                 laporan ringkas per notebook (.md)
├── src/
│   ├── pipeline/            paket pipeline (satu modul per tahap)
│   ├── notebook/            notebook 01 sampai 08 (wajib, berurutan) + 09 (pembanding DL, opsional)
│   ├── latih_mobilenetv3.py pembanding MobileNetV3 dari baris perintah
│   ├── buat_nb_09.py        pembangun berkas notebook 09 (dijalankan sekali)
│   ├── tools_buat_mask.py   perkakas pembuat mask (anotasi interaktif)
│   ├── uji_white_patch.py   uji ketahanan white-patch (pelengkap notebook 05)
│   ├── jalankan_semua.py    menjalankan notebook 01-08 dari baris perintah
│   └── periksa_hasil.py     pemeriksaan kelengkapan hasil
├── app/                     aplikasi web demo (backend FastAPI + frontend React/Vite)
│   ├── backend/             API inferensi FastAPI (port 8000)
│   ├── frontend/            antarmuka web React + Vite (port 5173)
│   └── start-dev.ps1        skrip cepat jalankan backend + frontend (Windows)
├── docs/                    proposal, laporan akhir, slide
├── requirements.txt
└── README.md
```

Aturan pemisahan folder: **`data/` berisi bahan** (masukan), **`results/` berisi bukti hasil**, **`figures/` gambar**, **`models/` model**, **`reports/` laporan ringkas. Pemisahan ini mencegah berkas hasil tercampur dengan data mentah.

### Model terlatih untuk rekan aplikasi web

Berkas bobot model **tidak diabaikan git**, supaya rekan yang mengerjakan aplikasi web bisa langsung mengunduhnya tanpa melatih ulang:

```bash
git clone <repo>
# berkas bobot sudah ikut terunduh:
#   models/model_bundle.joblib   (1,5 MB)
```

Isi `models/model_bundle.joblib` (format `joblib`, bukan `.pth` PyTorch - proyek ini memakai Random Forest, bukan jaringan saraf):

| Kunci | Isi |
|---|---|
| `model` | Random Forest terlatih (200 pohon) - metode usulan |
| `svm` | pipeline StandardScaler + SVC RBF - pembanding |
| `feature_names` | urutan 26 nama fitur; **wajib** dipakai apa adanya saat menghitung fitur |
| `cfg`, `bounds` | konfigurasi pipeline dan batas hue hasil pelatihan |
| `classes` | daftar kelas: `["menguning", "kering", "sehat"]` |

Cara memakainya (satu frame BGR → label, probabilitas, citra overlay):

```python
import sys; sys.path.insert(0, "src")
import joblib
import pipeline as pl

bundle = joblib.load("models/model_bundle.joblib")
hasil = pl.analyze_frame(frame_bgr, bundle)     # konfigurasi terbaik sudah terbaca di sini
print(hasil["label"], hasil["proba"], hasil["ms"])
```

Pembanding deep learning (notebook 09) menyimpan bobotnya sebagai `models/mobilenetv3_large_pcd.pth` dan `models/mobilenetv3_small_pcd.pth` (sekitar 17 MB dan 6 MB). Keduanya **tidak** diabaikan git, sama seperti `model_bundle.joblib`, supaya bisa dipakai tanpa melatih ulang.

Cara memakainya:

```python
import sys; sys.path.insert(0, "src")
import pipeline as pl

m = pl.muat_model("models/mobilenetv3_large_pcd.pth")
kelas, proba = pl.prediksi_bgr(m.model, frame_bgr)   # frame BGR dari OpenCV
```

Folder `app/` berisi aplikasi web lengkap (`app/backend/` + `app/frontend/`) yang langsung siap dijalankan setelah clone tanpa perlu melatih ulang model — lihat bagian **[Menjalankan Aplikasi Web (Setelah Clone)](#menjalankan-aplikasi-web-setelah-clone)** di bawah atau [`app/README.md`](app/README.md).

## Kode: paket `src/pipeline/`

Seluruh logika pipeline berada di satu paket, dipakai bersama oleh notebook dan aplikasi demo, sehingga tidak ada kode yang diduplikasi.

| Modul | Isi |
|---|---|
| `config.py` | konstanta, saklar tahap (`Cfg`), batas hue (`Bounds`), `SEED = 42` |
| `paths.py` | penentuan akar repo dan penataan folder luaran |
| `io_utils.py` | baca citra, daftar berkas, dHash, MD5, muat `splits.csv` |
| `preprocess.py` | tahap 1 |
| `segment.py` | tahap 2 |
| `morphology.py` | tahap 3 |
| `features.py` | tahap 4 (26 fitur) |
| `rules.py` | baseline aturan ambang + penyetelan batas hue |
| `metrics.py` | akurasi, macro-F1, F1/presisi/recall per kelas, IoU, Dice |
| `robustness.py` | uji ketahanan pencahayaan |
| `demo.py` | pemrosesan satu frame untuk aplikasi kamera |
| `reporting.py` | penulisan tabel (.csv) dan laporan ringkas (.md) |
| `cnn.py` | pembanding deep learning: MobileNetV3, transformasi citra, pelatihan dua tahap, hitung MAC |

## Menjalankan Aplikasi Web (Setelah Clone)

Bagian ini untuk langsung menjalankan website deteksi daun melati (`app/backend` + `app/frontend`). Untuk sekadar menjalankan aplikasi web, Anda **tidak perlu mengunduh dataset AJLCD-2025** karena berkas bobot model di folder `models/` (`model_bundle.joblib`, `mobilenetv3_small_pcd.pth`, `mobilenetv3_large_pcd.pth`) sudah ikut terunduh saat clone.

**Prasyarat:**
- Git
- Python 3.10 atau lebih baru (diuji pada Python 3.12)
- Node.js 18+ dan `npm`

### 1. Clone Repositori

```bash
git clone https://github.com/SigitKurnia05/Tubes-Pengolahan-Citra-Digital-Hayatitut.git
cd Tubes-Pengolahan-Citra-Digital-Hayatitut
```

### 2. Cara Cepat (Windows PowerShell)

Dari folder akar repositori, jalankan:

```powershell
.\app\start-dev.ps1
```

Skrip ini akan otomatis membuat virtual environment `app/backend/.venv` (memakai `py -3.12`), memasang dependensi backend & frontend bila belum ada, lalu membuka dua jendela PowerShell untuk server backend (`http://localhost:8000`) dan frontend (`http://localhost:5173`).

### 3. Cara Manual (Windows / macOS / Linux)

Buka **2 terminal terpisah** dari folder akar repositori.

**Terminal 1 — Backend (FastAPI, port `8000`):**

```bash
cd app/backend
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# macOS/Linux:          source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

> Catatan: di Windows tanpa GPU NVIDIA, bila ingin unduhan PyTorch lebih ringan (versi CPU), jalankan `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` sebelum atau bersama `pip install -r requirements.txt`. Tunggu hingga muncul `Application startup complete` (dapat dicek di `http://localhost:8000/api/health`).

**Terminal 2 — Frontend (React + Vite, port `5173`):**

```bash
cd app/frontend
npm install
npm run dev
```

### 4. Membuka Aplikasi

Buka **`http://localhost:5173`** di browser:
- **`/` (Beranda):** pengenalan sistem, daftar kondisi daun melati, ringkasan model, dan alur kerja.
- **`/deteksi` (Pemeriksaan):** unggah foto daun (atau uji pola sintetis) maupun deteksi langsung lewat kamera/webcam serta kalibrasi ambang HSV.
- **`/panduan` (Panduan):** ringkasan 4 tahap pipeline pengolahan citra dan status model yang terdeteksi di `models/`.

**Tips kendala umum:**
- **Status di navbar bertuliskan `Offline`:** pastikan terminal backend di port `8000` sudah selesai *startup* (pemuatan PyTorch pertama kali memakan beberapa detik), lalu klik tombol muat ulang (**↻**) di sebelah indikator status.
- **Gunakan `npm run dev` (bukan `npm run preview`):** proxy `/api` ke `http://localhost:8000` aktif otomatis di mode `vite` dev server.
- **Izin kamera:** saat memakai mode kamera foto, izinkan akses kamera di browser ketika diminta (tersedia di `localhost`).

## Instalasi

Prasyarat: Python 3.10 atau lebih baru (diuji pada Python 3.12).

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS/Linux:          source .venv/bin/activate
pip install -r requirements.txt
```

Versi pustaka dipatok **persis** pada `requirements.txt` karena angka hasil sudah diverifikasi dapat direproduksi dengan versi tersebut. Menaikkan versi `scikit-learn` atau `opencv-python` dapat menggeser angka, jadi lakukan dengan sadar dan jalankan ulang seluruh notebook.

Catatan: gunakan `opencv-python` (bukan `-headless`) karena `src/tools_buat_mask.py` memerlukan jendela GUI.

Untuk pembanding deep learning (notebook 09), pasang PyTorch versi CPU (opsional, tidak diperlukan notebook 01-08):

```bash
uv pip install --python .venv/Scripts/python.exe -r requirements-dl.txt \
    --index-url https://download.pytorch.org/whl/cpu
```

Tanpa `--index-url` di atas, paket `torch==...+cpu` tidak akan ditemukan karena hanya tersedia di indeks PyTorch. Ukuran unduhannya sekitar 250 MB. Bila PyTorch belum terpasang, notebook 09 berhenti dengan pesan yang menyebutkan perintah persis di atas, sedangkan notebook 01-08 tetap berjalan normal.

## Cara Menjalankan

1. Unduh dataset ke `data/raw/` sehingga menjadi `data/raw/AJLCD-2025/Healthy/...`
2. Buka folder repo di VS Code atau Jupyter, pilih kernel **Python (.venv PCD daun)**. Kernel ini menunjuk ke `.venv` repo ini. Bila belum terdaftar di mesin lain, daftarkan sendiri:

   ```bash
   python -m ipykernel install --user --name pcd-daun --display-name "Python (.venv PCD daun)"
   ```

   Definisi kernel portabel juga tersedia di `.jupyter/kernels/pipeline-venv/` (dipakai bila menjalankan notebook lewat `src/jalankan_semua.py`).
3. Jalankan notebook berurutan **01 → 08**. Setiap notebook membaca hasil notebook sebelumnya, dan berhenti dengan pesan jelas bila prasyaratnya belum ada.
4. Hasil muncul di `results/`, `figures/`, `reports/`, dan `models/`

Menjalankan seluruh notebook dari baris perintah:

```bash
python src/jalankan_semua.py        # jalankan 01-08 berurutan
```

| Notebook | Isi |
|---|---|
| 01 persiapan data | buang duplikat MD5, kelompokkan citra mirip, pembagian 70/15/15, QC visual |
| 02 baseline | aturan ambang HSV, penyetelan 2 ambang, confusion matrix |
| 03 metode usulan | penyetelan batas hue, 26 fitur, Random Forest + SVM, feature importance |
| 04 ablasi | 5 skenario ablasi (satu tahap diubah) + validasi silang berulang |
| 05 uji ketahanan | gangguan kecerahan dan white balance sintetis |
| 06 segmentasi & kecepatan | persiapan 30 citra bermask, IoU/Dice, pengukuran fps |
| 07 analisis kesalahan | pola kesalahan, keyakinan model, contoh visual |
| 08 ringkasan kelengkapan | pemeriksaan otomatis terhadap ketentuan Panduan dan target proposal |
| 09 deep learning (opsional) | pembanding MobileNetV3 (large + small) dengan transfer learning, 1.244 citra yang sama |

### Membuat mask (untuk angka IoU)

Mask 30 citra sudah tersedia di `data/processed/masking_set/masks/` dan dipakai notebook 06 untuk IoU/Dice. Bila ingin membuat atau memperbaiki mask, pakai perkakas berikut.

```bash
python src/tools_buat_mask.py
```

Kontrol jendela: seret dengan tombol kiri untuk menandai daun, roda tetikus untuk mengubah besar kuas, `r` menghapus, `s` menyimpan, `n` lanjut, `p` kembali, `q` keluar. Setelah selesai, jalankan ulang notebook 06 dan 08.

## Evaluasi

Pembagian data terstratifikasi 70% latih, 15% validasi, 15% uji dari citra unik (benih tetap 42), dengan data uji hanya dipakai sekali untuk pelaporan. Validasi silang berkelompok 5 lipatan dilakukan pada data latih.

Jumlah (latih/validasi/uji): menguning 175/37/37, kering 247/53/54, sehat 449/96/96; total 871/186/187.

Catatan teknis: pembagian memakai **StratifiedGroupKFold** yang menstratifikasi menurut nilai label. Karena itu angka hasil terikat pada penomoran label yang dipakai (0 = menguning, 1 = kering, 2 = sehat, mengikuti urutan alfabetis folder dataset). Mengubah penomoran label akan menggeser isi pembagian data — 54 citra dapat berpindah masuk/keluar data uji — sehingga seluruh metrik perlu dihitung ulang. Ini bersifat wajar dan tetap sah: proporsi kelas tetap terjaga dan tidak ada kebocoran data.

Skenario yang dibandingkan:

| Skenario | Deskripsi |
|---|---|
| Baseline | Aturan ambang HSV tanpa blur, CLAHE, morfologi, dan region labeling |
| Metode usulan | Seluruh tahap 1 sampai 5 dengan Random Forest |
| Ablasi 1 | Tanpa pra-pemrosesan (tanpa Gaussian blur dan CLAHE) |
| Ablasi 2 | Tanpa morphological filtering |
| Ablasi 3 | Tanpa region labeling |
| Ablasi 4 | Ruang warna HSV diganti RGB |
| Ablasi 5 | Random Forest diganti SVM RBF |
| Pembanding deep learning | MobileNetV3 `large` dan `small` (transfer learning ImageNet), notebook 09 |
| Uji ketahanan pencahayaan | Kecerahan (kanal V × 0,6 sampai 1,4) dan pergeseran white balance sintetis |

Kelompok tidak mengumpulkan data primer. Demo kamera bersifat kualitatif, memakai kertas putih sebagai latar dan slider kalibrasi ambang HSV pada aplikasi.

## Keterbatasan

- Model dilatih pada satu spesies (melati), satu perangkat (Xiaomi M2102J20SG), dan satu lokasi (Sonargaon, Bangladesh). Kemampuan generalisasi ke tanaman, perangkat, atau lokasi lain tidak diuji.
- Latar belakang dataset adalah kanvas putih, sehingga hasil evaluasi belum tentu berlaku pada latar nyata. Demo kamera tidak dievaluasi secara kuantitatif.
- Aplikasi demo hanya ditujukan untuk daun melati.
- Kelas menguning dipetakan dari kelas *Chlorosis* pada dataset; kriteria pelabelannya tidak dijelaskan oleh pembuat dataset.
- Mask acuan IoU hanya 30 citra dan bukan anotasi ahli, jadi IoU 0,909 bersifat indikatif.
- Uji ketahanan pencahayaan bersifat sintetis, jadi hanya menunjukkan arah kerentanan.
- Segmen citra yang ukuran pikselnya tidak sesuai dengan berkas XML anotasinya tidak dibahas; dataset hanya dipakai pada resolusi terseragamkan (1440×1080).

## Progress Pengerjaan

| Minggu | Tanggal | Kegiatan | Penanggung Jawab |
|---|---|---|---|
| 11 | 9–13 Nov 2026 | Penyusunan proposal, pengumpulan dan pelabelan data, baseline awal | Project Lead (proposal); Data Engineer & Annotator (unduh dan periksa data, pembagian data); Computer Vision Engineer (baseline awal) |
| 12 | 16–20 Nov 2026 | Implementasi tahapan pengolahan citra | Computer Vision Engineer (implementasi tahap 1 sampai 5); Data Engineer & Annotator (mask 30 citra); Application Engineer (kerangka aplikasi demo) |
| 13 | 23–27 Nov 2026 | Evaluasi dan ablasi | Evaluation & QA Analyst (evaluasi, ablasi, uji ketahanan); Computer Vision Engineer (penyetelan parameter) |
| 14 | 30 Nov–4 Des 2026 | Aplikasi demo, penyempurnaan, penyusunan laporan | Application Engineer (aplikasi dan video demo); Project Lead (laporan); seluruh anggota (penulisan bagian masing-masing) |
| 15 | 7–11 Des 2026 | Presentasi dan demo | Seluruh anggota |
| 16 | 14–18 Des 2026 | Presentasi dan demo | Seluruh anggota |

## Yang Belum Selesai

Diperiksa otomatis oleh notebook 08 (`results/08_kelengkapan.csv`). Yang masih terbuka:

- **Video demo dan slide** presentasi.
- **Laporan akhir 5 bab** dan lampiran catatan progres.
- **Minimal 3 sesi asistensi terverifikasi** (Minggu 11-14) di tab Progres.

## Sitasi dan Lisensi

Kode dalam repositori ini berlisensi MIT (lihat `LICENSE`). Dataset AJLCD-2025 berlisensi CC BY 4.0 dan dimiliki pembuatnya.

R. Ayon et al., "Arabian jasmine leaf condition dataset (AJLCD-2025)," Mendeley Data, V1, 2025, doi: 10.17632/nwdzwk89zs.1.
