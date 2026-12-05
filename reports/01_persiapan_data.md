# 01. Persiapan data

Laporan ringkas notebook 01. Semua angka dihitung ulang saat notebook dijalankan.

## Apa yang dikerjakan

Mendaftar berkas, membuang salinan persis (MD5), mengelompokkan citra kembar-hampir (dHash + connected components), lalu membagi data 70/15/15 dengan StratifiedGroupKFold.

## Angka ringkas

| nilai |
|---|
| 2570 |
| 1244 |
| 1326 |
| 1051 |
| 1 |
| 871 |
| 186 |
| 187 |
| 42 |
| 6 |

## Jumlah per kelas dan bagian

| kelas | berkas | unik | train | val | test | total_pakai |
|---|---|---|---|---|---|---|
| kering | 916 | 354 | 247 | 53 | 54 | 354 |
| menguning | 699 | 249 | 175 | 37 | 37 | 249 |
| sehat | 955 | 641 | 449 | 96 | 96 | 641 |
