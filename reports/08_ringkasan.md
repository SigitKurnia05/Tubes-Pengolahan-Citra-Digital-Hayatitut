# 08. Ringkasan kelengkapan terhadap Panduan dan proposal

Laporan ringkas notebook 08: pemeriksaan kelengkapan terhadap ketentuan Panduan Tugas Besar dan target proposal.

## Cara membaca

Setiap baris adalah satu butir yang diperiksa. Kolom 'status' bernilai TERCAPAI atau BELUM, dan kolom 'bukti' menyebut berkas yang bisa langsung dibuka untuk memeriksa.

## Tabel kelengkapan

| kategori | butir | target | capaian | status |
|---|---|---|---|---|
| Panduan | Minimal 3 konsep pengolahan citra berbeda | >= 3 konsep | 5 tahap: praproses, segmentasi, morfologi, region label, klasifikasi | TERCAPAI |
| Panduan | Ada baseline klasik sederhana | ada | aturan ambang HSV, tanpa tahap 1/3/4 | TERCAPAI |
| Panduan | Metode usulan dibandingkan dengan baseline | ada perbandingan | keduanya diuji pada data uji yang sama (186 citra) | TERCAPAI |
| Panduan | Ablasi sederhana (tahap dihilangkan/diganti) | >= 1 ablasi | 5 ablasi: A1-A4 + SVM RBF | TERCAPAI |
| Panduan | Metrik kinerja dilaporkan | akurasi, presisi, recall, F1, macro-F1 | semuanya tersimpan per kelas | TERCAPAI |
| Panduan | Analisis kasus gagal | ada | ada, 5 kesalahan dianalisis | TERCAPAI |
| Panduan | Implementasi dapat dijalankan ulang | ada petunjuk | paket src/pipeline + requirements.txt + notebook berurutan | TERCAPAI |
| Proposal | Macro-F1 metode usulan (data uji) | >= 0.85 | 0.9691 | TERCAPAI |
| Proposal | Selisih macro-F1 usulan - baseline | >= +0.05 | +0.3046 (usulan 0.9691 vs baseline 0.6645) | TERCAPAI |
| Proposal | Lima ablasi terlaporkan lengkap | 5 skenario + tabel | 5 skenario ablasi | TERCAPAI |
| Proposal | IoU segmentasi (30 citra bermask) | >= 0.85 | mask manual belum ada -> belum diukur | BELUM |
| Proposal | Kecepatan pemrosesan pada demo | >= 10 fps | 45.24 fps | TERCAPAI |

## Butir yang belum selesai

kategori                             butir                               capaian                                      bukti
Proposal IoU segmentasi (30 citra bermask) mask manual belum ada -> belum diukur data/processed/masking_set/masks/ (kosong)

## Di luar jangkauan notebook

- aplikasi demo kamera (app/) - Application Engineer
- video demo dan slide presentasi
- laporan akhir 5 bab dan lampiran catatan progres
- minimal 3 sesi asistensi terverifikasi (Minggu 11-14)
