# 07. Analisis kesalahan (kasus gagal)

Laporan ringkas notebook 07.

## Apa yang dikerjakan

Menelusuri seluruh kesalahan klasifikasi pada data uji, mengelompokkannya menjadi pola pasangan kelas, mengukur keyakinan model pada citra yang salah, dan menampilkan contoh visualnya.

## Ringkasan kesalahan

- citra uji: 187
- benar: 182 (97.3%)
- salah: 5 (2.7%)
- keyakinan rata-rata citra benar: 0.9403
- keyakinan rata-rata citra salah: 0.5605

## Pola kesalahan

| kelas | prediksi | jumlah | persen_dari_kesalahan |
|---|---|---|---|
| sehat | menguning | 3 | 60.0000 |
| menguning | sehat | 2 | 40.0000 |

## Daftar kesalahan

| berkas | kelas | prediksi | keyakinan | pct_green | pct_yellow | pct_brown |
|---|---|---|---|---|---|---|
| Healthy\Healthy_366.png | sehat | menguning | 0.6739 | 0.9047 | 0.0000 | 0.0910 |
| Cholorosis\Cholorosis_210.png | menguning | sehat | 0.5543 | 0.9660 | 0.0000 | 0.0312 |
| Cholorosis\Cholorosis_305.png | menguning | sehat | 0.5477 | 0.9773 | 0.0000 | 0.0207 |
| Healthy\Healthy_374.png | sehat | menguning | 0.5152 | 0.9682 | 0.0001 | 0.0283 |
| Healthy\Healthy_637.png | sehat | menguning | 0.5114 | 0.9352 | 0.0000 | 0.0617 |

## Cara membaca contoh visual

Lihat gambar `figures/07_contoh_kesalahan.png`. Kalau masker daun tidak menutupi daun dengan benar, sumber kesalahan ada di tahap segmentasi/morfologi. Kalau masker benar tetapi zona warnanya salah, sumbernya di ambang hue. Kalau keduanya benar, keterbatasan ada pada fitur atau model.
