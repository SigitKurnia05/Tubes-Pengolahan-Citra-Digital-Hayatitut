# Panduan Sinkronisasi Model PyTorch (`.pth`)

Website di `app/` sudah dirancang agar **langsung bisa membuka kamera dan menjalankan pipeline pra-pemrosesan + segmentasi HSV** secara paralel selagi model `.pth` masih dikerjakan oleh rekan tim.

Saat file `.pth` sudah siap, ikuti langkah berikut:

## 1. Pasang PyTorch di Environment Backend
Aktifkan virtual environment backend (`app/backend/.venv` atau `.venv` Python 3.12), lalu pasang `torch` dan `torchvision`:

```powershell
pip install torch torchvision
```

## 2. Simpan File `.pth` ke Folder `models/`
Taruh file model di root repositori folder `models/`:

```text
models/
└── mobilenet_v3_small.pth
```

> **Catatan:** Jika nama filenya berbeda (misalnya `best_jasmine.pth`), sistem tetap dapat menemukannya otomatis, atau atur `MODEL_FILENAME` dan `MODEL_ARCH` di `app/backend/.env`.

## 3. Format `.pth` yang Didukung Otomatis
`app/backend/services/model_loader.py` mendukung format standar PyTorch berikut:
1. **`state_dict` mentah** (`torch.save(model.state_dict(), "mobilenet_v3_small.pth")`) untuk arsitektur `mobilenet_v3_small`, `mobilenet_v3_large`, `resnet18`, `resnet34`, `resnet50`, `efficientnet_b0`, `densenet121`.
2. **Checkpoint dictionary** (`torch.save({"model_state_dict": ..., "arch": "mobilenet_v3_small", "class_names": ["menguning", "kering", "sehat"], "img_size": 224}, ...)`).
3. **Full model** (`torch.save(model, ...)`) atau **TorchScript** (`torch.jit.script(model).save(...)`).

## 4. Urutan Label Kelas & Pra-pemrosesan Standar
- **Urutan default kelas** mengikuti urutan alfabetis folder AJLCD-2025:
  - `0`: `Cholorosis` -> `menguning`
  - `1`: `Dried Leaf` -> `kering`
  - `2`: `Healthy` -> `sehat`
- **Urutan berbeda?** Simpan `class_names` atau `class_to_idx` di dalam checkpoint `.pth` (atau sesuaikan `CLASS_INDEX_MAP` di `app/backend/core/config.py`).
- **Pra-pemrosesan input inferensi PyTorch:** RGB, resize `224×224`, normalisasi ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

## 5. Verifikasi Sinkronisasi
1. Klik tombol **Cek Model .pth** di halaman web (atau buka `GET http://localhost:8000/api/health`).
2. Pastikan indikator berubah menjadi **Model .pth Aktif (`mobilenet_v3_small.pth`)**.
