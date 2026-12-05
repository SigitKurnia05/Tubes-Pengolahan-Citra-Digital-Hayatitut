# 05. Uji ketahanan pencahayaan (sintetis)

Laporan ringkas notebook 05 (uji ketahanan pencahayaan).

## Apa yang dikerjakan

Citra uji diberi gangguan sintetis: kecerahan (kanal V x0,6 sampai x1,4) dan pergeseran white balance. Baseline dan metode usulan dinilai ulang.

## Hasil

| kondisi | macroF1_baseline | macroF1_usulan_RF | akurasi_usulan | turun_baseline | turun_usulan | selisih_usulan_minus_baseline |
|---|---|---|---|---|---|---|
| asli | 0.6645 | 0.9691 | 0.9733 | 0.0000 | 0.0000 | 0.3046 |
| V x0.6 | 0.4950 | 0.9260 | 0.9305 | 0.1695 | 0.0431 | 0.4310 |
| V x0.8 | 0.6364 | 0.9754 | 0.9786 | 0.0281 | -0.0064 | 0.3391 |
| V x1.2 | 0.6982 | 0.9811 | 0.9840 | -0.0337 | -0.0121 | 0.2829 |
| V x1.4 | 0.6972 | 0.9814 | 0.9840 | -0.0327 | -0.0124 | 0.2842 |
| WB hangat (R x1.15, B x0.85) | 0.3916 | 0.2560 | 0.3369 | 0.2729 | 0.7130 | -0.1356 |
| WB dingin (R x0.85, B x1.15) | 0.5176 | 0.6070 | 0.6898 | 0.1469 | 0.3620 | 0.0894 |

## Kondisi terburuk

WB hangat (R x1.15, B x0.85): usulan 0.2560 (turun +0.7130), baseline 0.3916.

## Cara membaca

Penurunan tajam pada pergeseran white balance menunjukkan fitur warna sensitif terhadap warna cahaya. Untuk demo kamera: kunci white balance dan exposure bila memungkinkan, dan pakai kertas putih sebagai latar.

## Batasan

Gangguan ini sintetis, jadi hanya menunjukkan arah kerentanan - bukan pengukuran kinerja di kondisi lapangan.
