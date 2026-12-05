"""Pembanding *deep learning*: MobileNetV3 dengan *transfer learning*.

Peran modul ini
---------------
Pipeline pengolahan citra klasik (tahap 1-5, lihat :mod:`pipeline.features`)
adalah metode usulan proyek. Modul ini menambahkan **satu model pembanding**
berbasis jaringan saraf konvolusi, yaitu MobileNetV3, yang dilatih pada
pembagian data yang **sama persis** dengan ``data/processed/splits.csv``.
Dengan begitu angka keduanya bisa dibandingkan secara adil.

Istilah yang dipakai (dijelaskan sekali di sini)
------------------------------------------------
* **CNN (convolutional neural network)** - jaringan saraf yang mempelajari pola
  lokal pada citra lewat operasi konvolusi (jendela kecil yang digeser).
  Berbeda dari pipeline klasik, fitur tidak dirancang manusia, melainkan
  dipelajari dari data.
* **MobileNetV3** - arsitektur CNN ringan dari Howard dkk. (2019) yang dibuat
  untuk perangkat berdaya rendah. Tersedia dua varian: ``large`` dan ``small``.
* **Transfer learning** - memakai bobot yang sudah dilatih pada ImageNet
  (1.000 kelas objek umum) lalu menyesuaikan lapisan terakhirnya untuk tugas
  kita (3 kelas kondisi daun). Cara ini hemat data dan waktu.
* **Backbone / head** - *backbone* adalah deretan lapisan konvolusi yang
  mengekstrak fitur; *head* adalah lapisan pengklasifikasi di ujung jaringan.
* **Fine-tuning** - setelah *head* dilatih, seluruh lapisan (termasuk
  *backbone*) dilatih ulang dengan laju belajar (learning rate) lebih kecil.
* **MAC (multiply-accumulate)** - satu operasi kali-tambah. Beban hitung model
  biasanya dilaporkan sebagai MAC; jumlah **FLOPs = 2 x MAC**.

Modul ini sengaja **tidak** memakai GPU: perangkat yang dipakai proyek ini
hanya punya 2 GB memori grafis, dan datasetnya kecil (1.244 citra), sehingga
pelatihan di CPU (prosesor) cukup dan hasilnya lebih mudah diulang.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import CLASSES, SEED

# Normalisasi ImageNet. Bobot awal MobileNetV3 dilatih dengan rata-rata dan
# simpangan baku kanal seperti ini, jadi masukan kita harus disamakan.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Sisi citra masukan yang dipakai MobileNetV3 (baku dari torchvision).
IMG_SIZE_CNN = 224

# Nama varian -> (fungsi pembuat model, bobot pralatih ImageNet).
_VARIAN = ("large", "small")


def _torch():
    """Impor torch secara tertunda.

    Notebook 01-08 tidak membutuhkan PyTorch. Dengan impor tertunda, paket
    ``pipeline`` tetap bisa dipakai walau PyTorch belum terpasang; galat baru
    muncul saat modul ini benar-benar dipanggil.
    """
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError as exc:            # pragma: no cover
        raise ModuleNotFoundError(
            "PyTorch belum terpasang di lingkungan ini. Pasang dulu dengan:\n"
            "    uv pip install --python .venv/Scripts/python.exe "
            "torch torchvision --index-url https://download.pytorch.org/whl/cpu"
        ) from exc
    return torch


# ---------------------------------------------------------------------------
# Transformasi citra
# ---------------------------------------------------------------------------
def buat_transform(latih: bool, ukuran: int = IMG_SIZE_CNN):
    """Rangkaian transformasi citra untuk pelatihan atau pengujian.

    Saat **latih** dipakai pembesaran data (augmentasi) ringan: potong acak
    85-100% luas citra, cermin horizontal, dan sedikit perubahan kecerahan
    serta kontras. Augmentasi sengaja dibuat ringan karena latar dataset
    seragam (kanvas putih); gangguan berat justru bisa mengaburkan beda kelas.

    Saat **uji** dipakai jalur tetap: perkecil sisi pendek ke 256 piksel lalu
    potong tengah 224 x 224. Jalur tetap ini penting supaya hasil uji tidak
    berubah-ubah setiap kali dijalankan.
    """
    from torchvision import transforms

    if latih:
        return transforms.Compose([
            transforms.RandomResizedCrop(ukuran, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(int(round(ukuran * 256 / 224))),
        transforms.CenterCrop(ukuran),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class DaunDataset:
    """Dataset kecil berisi citra BGR (keluaran OpenCV) dan labelnya.

    Citra sudah dibaca lebih dulu oleh :func:`pipeline.load_split` sebagai
    larik NumPy BGR, jadi kelas ini hanya perlu mengubah urutan kanal ke RGB
    (yang diharapkan torchvision), membungkusnya menjadi ``PIL.Image``, lalu
    menerapkan transformasi.

    ``torch.utils.data.Dataset`` hanya dipakai sebagai kelas induk bila torch
    tersedia; untuk itu pewarisannya dilakukan di dalam metode ``__init__``
    lewat :func:`daun_dataset_class`.
    """

    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = [int(v) for v in labels]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx):
        from PIL import Image

        bgr = self.images[idx]
        rgb = bgr[:, :, ::-1]                    # BGR (OpenCV) -> RGB (torchvision)
        img = Image.fromarray(np.ascontiguousarray(rgb))
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def daun_dataset_class():
    """Kembalikan kelas dataset yang benar-benar mewarisi ``torch.utils.data.Dataset``.

    Dipisah dari :class:`DaunDataset` supaya modul ini bisa diimpor walau
    PyTorch belum terpasang (lihat :func:`_torch`).
    """
    torch = _torch()
    from torch.utils.data import Dataset

    # Urutan induk penting: DaunDataset HARUS di depan, karena
    # ``torch.utils.data.Dataset`` mendefinisikan ``__getitem__`` yang hanya
    # melempar NotImplementedError. Bila urutannya dibalik, metode itu yang
    # terpakai (aturan MRO) dan DataLoader gagal.
    class _DaunDataset(DaunDataset, Dataset):
        pass

    _DaunDataset.__name__ = "DaunDataset"
    _DaunDataset.__qualname__ = "DaunDataset"
    return _DaunDataset


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def bangun_model(variant: str = "large", dropout: float | None = None,
                 freeze_backbone: bool = False):
    """Buat MobileNetV3 dengan bobot awal ImageNet dan *head* 3 kelas.

    Parameter
    ---------
    variant : {"large", "small"}
        Varian arsitektur. ``large`` lebih akurat, ``small`` lebih ringan.
    dropout : float | None
        Peluang *dropout* (mematikan sebagian neuron secara acak saat latih
        untuk mencegah hafal data). ``None`` = pakai nilai bawaan torchvision.
    freeze_backbone : bool
        True = seluruh lapisan konvolusi dibekukan, hanya *head* yang dilatih.
        Dipakai pada tahap pemanasan (warm-up) sebelum fine-tuning.
    """
    torch = _torch()
    from torch import nn
    from torchvision import models

    if variant not in _VARIAN:
        raise ValueError(f"variant harus salah satu dari {_VARIAN}, bukan {variant!r}")

    if variant == "large":
        bobot = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
        model = models.mobilenet_v3_large(weights=bobot)
    else:
        bobot = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model = models.mobilenet_v3_small(weights=bobot)

    # Bekukan backbone bila diminta (tahap pemanasan).
    for p in model.features.parameters():
        p.requires_grad = not freeze_backbone

    # Ganti pengklasifikasi terakhir: 1280 (large) / 1024 (small) -> 3 kelas.
    # Susunan classifier torchvision: [Linear, Hardswish, Dropout, Linear],
    # jadi indeks -2 adalah Dropout dan -1 adalah Linear penentu kelas.
    masuk = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(masuk, len(CLASSES))
    if dropout is not None:
        lama = model.classifier[-2]
        if isinstance(lama, nn.Dropout):
            lama.p = float(dropout)
    return model


def jumlah_parameter(model) -> dict:
    """Hitung jumlah parameter: total, yang bisa dilatih, dan ukuran berkas kasar."""
    total = sum(p.numel() for p in model.parameters())
    latih = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "parameter_total": int(total),
        "parameter_dilatih": int(latih),
        # 4 byte per parameter float32, dinyatakan dalam MB.
        "perkiraan_MB_float32": round(total * 4 / 1e6, 2),
    }


def hitung_macs(model, ukuran: int = IMG_SIZE_CNN) -> dict:
    """Hitung MAC satu kali inferensi (batch 1) memakai ``FlopCounterMode``.

    MAC (multiply-accumulate) adalah ukuran beban hitung. Hubungannya dengan
    FLOPs: **FLOPs = 2 x MAC**, karena setiap MAC terdiri atas satu perkalian
    dan satu penjumlahan. Nilai MAC dipakai untuk membandingkan berat model,
    bukan untuk menilai akurasi.
    """
    torch = _torch()
    from torch.utils.flop_counter import FlopCounterMode

    model.eval()
    contoh = torch.zeros(1, 3, ukuran, ukuran)
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(contoh)
        flops = int(fc.get_total_flops())
    except Exception as exc:                     # noqa: BLE001
        return {"macs": None, "flops": None, "catatan": f"tidak terukur: {exc}"}
    return {"macs": flops // 2, "flops": flops}


def prediksi_bgr(model, bgr, ukuran: int = IMG_SIZE_CNN):
    """Prediksi satu citra BGR (OpenCV) -> (indeks kelas, probabilitas per kelas).

    Fungsi ini disediakan agar aplikasi demo bisa memakai model ini dengan cara
    yang sama seperti ``pipeline.analyze_frame`` untuk model klasik.
    """
    torch = _torch()
    from PIL import Image

    tf = buat_transform(latih=False, ukuran=ukuran)
    img = Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
    x = tf(img).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        logit = model(x)
        proba = torch.softmax(logit, dim=1)[0].numpy()
    return int(proba.argmax()), proba


# ---------------------------------------------------------------------------
# Penyimpanan model
# ---------------------------------------------------------------------------
@dataclass
class ModelCNN:
    """Wadah model terlatih beserta keterangan yang dibutuhkan saat memakainya."""

    model: object
    variant: str = "large"
    ukuran: int = IMG_SIZE_CNN
    classes: list = field(default_factory=lambda: list(CLASSES))
    keterangan: dict = field(default_factory=dict)


def simpan_model(path, model, variant: str, keterangan: dict | None = None,
                 ukuran: int = IMG_SIZE_CNN):
    """Simpan bobot + keterangan ke satu berkas ``.pth``.

    Yang disimpan bukan hanya bobot, tetapi juga nama varian, ukuran citra,
    urutan kelas, dan konfigurasi latih. Tanpa keterangan itu, berkas bobot
    tidak bisa dipakai ulang dengan benar.
    """
    torch = _torch()
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "variant": variant,
        "ukuran": int(ukuran),
        "classes": list(CLASSES),
        "keterangan": keterangan or {},
    }, path)
    return path


def muat_model(path, peta_lokasi="cpu") -> ModelCNN:
    """Muat berkas ``.pth`` hasil :func:`simpan_model` menjadi :class:`ModelCNN`."""
    torch = _torch()
    bundel = torch.load(str(path), map_location=peta_lokasi, weights_only=False)
    model = bangun_model(bundel.get("variant", "large"))
    model.load_state_dict(bundel["state_dict"])
    model.eval()
    return ModelCNN(
        model=model,
        variant=bundel.get("variant", "large"),
        ukuran=int(bundel.get("ukuran", IMG_SIZE_CNN)),
        classes=list(bundel.get("classes", CLASSES)),
        keterangan=dict(bundel.get("keterangan", {})),
    )


# ---------------------------------------------------------------------------
# Pelatihan dan evaluasi
# ---------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    """Tetapkan benih acak agar hasil bisa diulang (CPU saja)."""
    torch = _torch()
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def buat_loader(images, labels, transform, batch_size: int = 32,
                shuffle: bool = False, seed: int = SEED):
    """Bungkus citra + label menjadi ``DataLoader``.

    ``num_workers=0`` dipilih dengan sadar: pada Windows, proses pekerja
    tambahan sering gagal mengimpor modul proyek dan justru memperlambat
    pelatihan. Pembacaan citra sudah dilakukan lebih dulu, jadi beban
    ``DataLoader`` di sini ringan.
    """
    torch = _torch()
    from torch.utils.data import DataLoader

    cls = daun_dataset_class()
    ds = cls(images, labels, transform=transform)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=g if shuffle else None,
        drop_last=False,
    )


def _evaluasi_loader(model, loader, device="cpu"):
    """Jalankan model atas satu loader; kembalikan label benar, prediksi, probabilitas."""
    torch = _torch()

    model.eval()
    semua_y, semua_p, semua_proba = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logit = model(x)
            proba = torch.softmax(logit, dim=1)
            semua_y.append(y.numpy())
            semua_p.append(proba.argmax(dim=1).numpy())
            semua_proba.append(proba.numpy())
    return (
        np.concatenate(semua_y) if semua_y else np.array([], dtype=int),
        np.concatenate(semua_p) if semua_p else np.array([], dtype=int),
        np.concatenate(semua_proba) if semua_proba else np.zeros((0, len(CLASSES))),
    )


def makro_f1(y_true, y_pred) -> float:
    """Macro-F1 dari label integer, memakai scikit-learn (metrik resmi proyek)."""
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, average=None, labels=[0, 1, 2]).mean())


def latih(
    model,
    loader_latih,
    loader_val,
    *,
    epoch_warmup: int = 3,
    epoch_finetune: int = 12,
    lr_head: float = 1e-3,
    lr_finetune: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 4,
    device: str = "cpu",
    verbose: bool = True,
    log=None,
) -> tuple[dict, list, object]:
    """Latih model dua tahap dan kembalikan (riwayat, daftar epoch, bobot terbaik).

    Tahap 1 - **pemanasan**: backbone dibekukan, hanya *head* dilatih dengan
    laju belajar lebih besar. Tujuannya menyesuaikan pengklasifikasi baru tanpa
    merusak fitur ImageNet.

    Tahap 2 - **fine-tuning**: seluruh lapisan dilatih dengan laju belajar
    kecil, diturunkan setengah setiap 5 epoch.

    Pemilihan model akhir memakai **macro-F1 pada data validasi**, dan
    pelatihan berhenti lebih awal (*early stopping*) bila tidak membaik selama
    ``patience`` epoch. Data uji sama sekali tidak dipakai pada tahap ini.

    Mengembalikan
    -------------
    (riwayat, daftar_epoch, bobot_terbaik)
        ``riwayat`` = dict berisi daftar nilai per epoch; ``bobot_terbaik`` =
        ``state_dict`` pada epoch terbaik (salinan, bukan rujukan).
    """
    torch = _torch()
    from torch import nn
    import copy

    device = torch.device(device)
    model.to(device)

    # Timpang kelas ditangani dengan bobot kelas pada fungsi kerugian, sama
    # seperti `class_weight="balanced"` pada pipeline klasik.
    sebaran = np.bincount(loader_latih.dataset.labels, minlength=len(CLASSES)).astype(float)
    bobot_kelas = torch.tensor(
        (sebaran.sum() / (len(CLASSES) * np.maximum(sebaran, 1))), dtype=torch.float32
    ).to(device)
    kriteria = nn.CrossEntropyLoss(weight=bobot_kelas)

    riwayat = {"epoch": [], "tahap": [], "loss_latih": [], "macro_f1_val": [],
               "akurasi_val": [], "lr": []}
    bobot_terbaik, f1_terbaik, epoch_terbaik, sabar = None, -1.0, -1, 0
    daftar_epoch = []

    def _satu_tahap(nama, jumlah, optimizer, penjadwal=None):
        nonlocal bobot_terbaik, f1_terbaik, epoch_terbaik, sabar
        for i in range(jumlah):
            model.train()
            total, n = 0.0, 0
            for x, y in loader_latih:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = kriteria(model(x), y)
                loss.backward()
                optimizer.step()
                total += float(loss.item()) * len(y)
                n += len(y)
            y_val, p_val, _ = _evaluasi_loader(model, loader_val, device)
            f1 = makro_f1(y_val, p_val)
            akurasi = float((y_val == p_val).mean())
            epoch_ke = len(daftar_epoch) + 1
            daftar_epoch.append(epoch_ke)
            riwayat["epoch"].append(epoch_ke)
            riwayat["tahap"].append(nama)
            riwayat["loss_latih"].append(total / max(n, 1))
            riwayat["macro_f1_val"].append(f1)
            riwayat["akurasi_val"].append(akurasi)
            riwayat["lr"].append(float(optimizer.param_groups[0]["lr"]))
            if penjadwal is not None:
                # Laju belajar diturunkan SETELAH epoch selesai dievaluasi,
                # sehingga nilai `lr` yang tercatat adalah laju yang dipakai.
                penjadwal.step()
            if verbose:
                pesan = (f"  epoch {epoch_ke:2d} [{nama}] loss {total/max(n,1):.4f} | "
                         f"val akurasi {akurasi:.4f} | val macro-F1 {f1:.4f}")
                print(pesan, flush=True)
                if log is not None:
                    log(pesan)
            if f1 > f1_terbaik:
                f1_terbaik, epoch_terbaik = f1, epoch_ke
                bobot_terbaik = copy.deepcopy(model.state_dict())
                sabar = 0
            else:
                sabar += 1
                if sabar >= patience:
                    return True
        return False

    # --- tahap 1: pemanasan (hanya head) -----------------------------------
    for p in model.features.parameters():
        p.requires_grad = False
    opt1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr_head, weight_decay=weight_decay,
    )
    berhenti = _satu_tahap("warmup", epoch_warmup, opt1)

    # --- tahap 2: fine-tuning seluruh lapisan ------------------------------
    if not berhenti:
        for p in model.features.parameters():
            p.requires_grad = True
        opt2 = torch.optim.AdamW(model.parameters(), lr=lr_finetune, weight_decay=weight_decay)
        penurun = torch.optim.lr_scheduler.StepLR(opt2, step_size=5, gamma=0.5)
        _satu_tahap("finetune", epoch_finetune, opt2, penjadwal=penurun)

    riwayat["epoch_terbaik"] = epoch_terbaik
    riwayat["macro_f1_val_terbaik"] = f1_terbaik
    if bobot_terbaik is not None:
        model.load_state_dict(bobot_terbaik)
    return riwayat, daftar_epoch, bobot_terbaik


def evaluasi(model, images, labels, ukuran: int = IMG_SIZE_CNN, batch_size: int = 32,
             device: str = "cpu"):
    """Evaluasi model atas sekumpulan citra; kembalikan (y_true, y_pred, proba)."""
    torch = _torch()

    loader = buat_loader(images, labels, buat_transform(latih=False, ukuran=ukuran),
                         batch_size=batch_size, shuffle=False)
    model.to(torch.device(device))
    return _evaluasi_loader(model, loader, device)
