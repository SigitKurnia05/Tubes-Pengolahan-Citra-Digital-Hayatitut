# 02. Baseline: aturan ambang HSV

Laporan ringkas notebook 02 (baseline).

## Apa yang dikerjakan

Aturan if-else pada persentase piksel cokelat dan kuning, tanpa pra-pemrosesan, morfologi, dan region labeling. Dua ambang disetel pada data latih.

## Ambang terpilih

- `pct_brown >= 0.06` -> kering
- `pct_yellow >= 0.03` -> menguning
- macro-F1 data latih = 0.6806

## Hasil

| split | akurasi | macro_F1 | presisi_menguning | presisi_kering | presisi_sehat | recall_menguning | recall_kering | recall_sehat | F1_menguning | F1_kering | F1_sehat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| val | 0.8280 | 0.7336 | 0.7143 | 0.8947 | 0.8087 | 0.2703 | 0.9623 | 0.9688 | 0.3922 | 0.9273 | 0.8815 |
| uji | 0.8075 | 0.6645 | 0.6250 | 0.7826 | 0.8364 | 0.1351 | 1.0000 | 0.9583 | 0.2222 | 0.8780 | 0.8932 |

## Catatan

F1 kelas menguning paling rendah (0.222 pada data uji), sehingga baseline sering tertukar antara menguning dan sehat/kering. Inilah celah yang diisi metode usulan pada notebook 03.
