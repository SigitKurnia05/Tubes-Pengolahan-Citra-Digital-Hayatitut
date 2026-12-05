# Aplikasi Web Deteksi Kondisi Daun Melati (`app/`)

Website demo kamera real-time dan klasifikasi citra kondisi daun melati (*Sehat*, *Menguning/Klorosis*, *Kering*).

## Struktur
- `app/backend/` — FastAPI + OpenCV pipeline (pra-pemrosesan, segmentasi HSV, morfologi, region labeling, dan pemuat model `.pth`)
- `app/frontend/` — React + Vite (akses kamera real-time, unggah citra, panel kalibrasi HSV, visualisasi tahapan pipeline)
- `app/MODEL_SYNC_GUIDE.md` — Panduan sinkronisasi file `.pth` dari rekan tim

## Cara Menjalankan Manual

### 1. Backend (FastAPI)
```powershell
cd app/backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 2. Frontend (React + Vite)
```powershell
cd app/frontend
npm install
npm run dev
```

Lalu buka `http://localhost:5173` di browser dan klik **Buka Kamera**.

## Cara Cepat (Windows PowerShell)
Dari folder `app/`:
```powershell
.\start-dev.ps1
```
