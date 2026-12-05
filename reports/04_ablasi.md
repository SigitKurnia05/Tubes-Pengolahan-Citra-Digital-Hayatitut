# 04. Ablasi: kontribusi setiap tahap

Laporan ringkas notebook 04 (ablasi).

## Apa yang dikerjakan

Lima skenario ablasi (satu komponen diubah tiap skenario) dievaluasi pada data uji yang sama, ditambah validasi silang berulang 5 lipatan x 3 ulangan pada seluruh citra unik.

## Hasil pada data validasi dan uji

| skenario | val_akurasi | val_macro_F1 | uji_akurasi | uji_macro_F1 | uji_F1_menguning | uji_F1_kering | uji_F1_sehat |
|---|---|---|---|---|---|---|---|
| Baseline (aturan HSV) | 0.8280 | 0.7336 | 0.8075 | 0.6645 | 0.2222 | 0.8780 | 0.8932 |
| Metode usulan (RF) | 0.9839 | 0.9811 | 0.9733 | 0.9691 | 0.9333 | 1.0000 | 0.9738 |
| Ablasi A1_tanpa_pra | 0.9892 | 0.9877 | 0.9893 | 0.9875 | 0.9730 | 1.0000 | 0.9896 |
| Ablasi A2_tanpa_morfologi | 0.9839 | 0.9811 | 0.9786 | 0.9754 | 0.9474 | 1.0000 | 0.9789 |
| Ablasi A3_tanpa_region | 0.9194 | 0.9072 | 0.9091 | 0.8911 | 0.7606 | 1.0000 | 0.9128 |
| Ablasi A4_RGB | 0.9892 | 0.9877 | 0.9786 | 0.9750 | 0.9459 | 1.0000 | 0.9792 |
| Ablasi 5 (SVM RBF) | 0.9462 | 0.9420 | 0.9626 | 0.9586 | 0.9136 | 1.0000 | 0.9622 |

## Validasi silang berulang

| skenario | macroF1_rata2 | simpangan_baku | n_lipatan |
|---|---|---|---|
| A4_RGB | 0.9898 | 0.0054 | 15 |
| A1_tanpa_pra | 0.9748 | 0.0091 | 15 |
| usulan | 0.9703 | 0.0130 | 15 |
| A2_tanpa_morfologi | 0.9675 | 0.0169 | 15 |
| A3_tanpa_region | 0.8882 | 0.0228 | 15 |
| Baseline | 0.6779 | 0.0364 | 15 |

## Cara membaca

Bandingkan tiap baris dengan 'Metode usulan (RF)'. Selisih negatif berarti tahap itu menyumbang; selisih positif berarti tahap itu tidak menyumbang pada dataset ini dan harus dilaporkan apa adanya.

## Catatan

Angka CV sedikit optimistis karena batas hue disetel dari data latih awal. Gunakan untuk membandingkan skenario, bukan sebagai angka akhir.
