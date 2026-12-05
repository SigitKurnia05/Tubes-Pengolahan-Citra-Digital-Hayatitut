# 09. Pembanding deep learning: MobileNetV3 (transfer learning)

Laporan ringkas pelatihan MobileNetV3 sebagai model pembanding. Dibuat oleh `src/latih_mobilenetv3.py`.

## Apa yang dikerjakan

MobileNetV3 (varian large dan small) dilatih dengan transfer learning dari bobot ImageNet pada pembagian data yang sama persis dengan pipeline klasik (`splits.csv`, benih 42). Pelatihan dua tahap: pemanasan dengan backbone dibekukan, lalu fine-tuning seluruh lapisan dengan laju belajar lebih kecil. Model akhir dipilih dari macro-F1 data validasi.

## Ringkasan hasil data uji

| model | akurasi | macro_F1 | F1_menguning | F1_kering | F1_sehat |
|---|---|---|---|---|---|
| MobileNetV3-large | 0.9626 | 0.9534 | 0.8955 | 1.0000 | 0.9648 |
| MobileNetV3-small | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Hasil lengkap validasi dan uji

| model | split | akurasi | macro_F1 | presisi_menguning | presisi_kering | presisi_sehat | recall_menguning | recall_kering | recall_sehat | F1_menguning | F1_kering | F1_sehat |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MobileNetV3-large | val | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| MobileNetV3-large | uji | 0.9626 | 0.9534 | 1.0000 | 1.0000 | 0.9320 | 0.8108 | 1.0000 | 1.0000 | 0.8955 | 1.0000 | 0.9648 |
| MobileNetV3-small | val | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| MobileNetV3-small | uji | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Biaya model

| model | parameter_total | parameter_dilatih | perkiraan_MB_float32 | macs | flops |
|---|---|---|---|---|---|
| MobileNetV3-large | 4205875 | 4205875 | 16.8200 | 215313600 | 430627200 |
| MobileNetV3-small | 1520931 | 1520931 | 6.0800 | 55489472 | 110978944 |

## Perbandingan dengan pipeline klasik (data uji)

| model | akurasi | macro_F1 |
|---|---|---|
| MobileNetV3-small | 1.0000 | 1.0000 |
| Usulan: 26 fitur + Random Forest | 0.9733 | 0.9691 |
| Pembanding klasik: SVM RBF | 0.9626 | 0.9586 |
| MobileNetV3-large | 0.9626 | 0.9534 |

## Setelan pelatihan

| varian | epoch_terbaik | batch | lr_head | lr_finetune | weight_decay |
|---|---|---|---|---|---|
| large | 10 | 32 | 0.0010 | 0.0001 | 0.0001 |
| small | 12 | 32 | 0.0010 | 0.0001 | 0.0001 |

## Catatan

Data uji tidak dipakai untuk memilih model maupun menyetel apa pun; pemilihan memakai macro-F1 data validasi. Augmentasi sengaja ringan karena latar dataset seragam (kanvas putih).

Dua hal harus dibaca hati-hati. Pertama, bila salah satu varian mencapai macro-F1 1,0000 pada data uji, itu bukan bukti keunggulan umum: dataset ini hanya 187 citra uji dengan latar kanvas putih dan kelas yang ditentukan warna daun, sehingga memang mudah dipisahkan. Kedua, pemilihan epoch memakai data validasi (186 citra), dan peringkat pada validasi belum tentu sama dengan peringkat pada data uji; selisih antar-varian di sini karena itu tidak boleh disebut berbeda secara meyakinkan.

Angka pada laporan ini dapat diulang dari berkas bobot yang tersimpan (`src/periksa_dl.py`), tetapi bisa bergeser sedikit bila jumlah epoch atau versi PyTorch diubah.
