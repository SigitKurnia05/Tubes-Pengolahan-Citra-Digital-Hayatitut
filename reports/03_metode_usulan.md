# 03. Metode usulan: 26 fitur + Random Forest

Laporan ringkas notebook 03 (metode usulan).

## Apa yang dikerjakan

Batas hue disetel pada data latih, 26 fitur diekstrak (tahap 1-4), lalu Random Forest (usulan) dan SVM RBF (pembanding) dilatih dengan validasi silang berkelompok 5 lipatan.

## Batas hue terpilih

b_hi = 24, y_hi = 34, g_hi = 90 (dari 36 kombinasi yang diuji)

## Hiperparameter terpilih

- RF: {'max_depth': 10, 'min_samples_leaf': 1, 'n_estimators': 200} (CV macro-F1 0.9621)
- SVM: {'svc__C': 100, 'svc__gamma': 0.1} (CV macro-F1 0.9183)

## Hasil data validasi dan uji

| model | split | akurasi | macro_F1 | presisi_menguning | presisi_kering | presisi_sehat | recall_menguning | recall_kering | recall_sehat | F1_menguning | F1_kering | F1_sehat |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Metode usulan (RF) | val | 0.9839 | 0.9811 | 0.9722 | 1.0000 | 0.9794 | 0.9459 | 1.0000 | 0.9896 | 0.9589 | 1.0000 | 0.9845 |
| Metode usulan (RF) | uji | 0.9733 | 0.9691 | 0.9211 | 1.0000 | 0.9789 | 0.9459 | 1.0000 | 0.9688 | 0.9333 | 1.0000 | 0.9738 |
| SVM RBF | val | 0.9462 | 0.9420 | 0.7872 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8958 | 0.8810 | 1.0000 | 0.9451 |
| SVM RBF | uji | 0.9626 | 0.9586 | 0.8409 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9271 | 0.9136 | 1.0000 | 0.9622 |

## 10 fitur terpenting

| fitur | importance |
|---|---|
| pct_green | 0.1557 |
| reg_largest_abn | 0.1416 |
| hue02 | 0.1284 |
| reg_solidity | 0.1092 |
| pct_brown | 0.1013 |
| reg_largest_leaf | 0.0841 |
| hue01 | 0.0642 |
| hue03 | 0.0539 |
| hue04 | 0.0534 |
| pct_yellow | 0.0407 |

## Catatan

Angka CV di atas hanya untuk memilih setelan; angka yang dilaporkan sebagai hasil akhir adalah nilai pada data uji.
