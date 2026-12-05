# 06. Segmentasi dan kecepatan

Laporan ringkas notebook 06.

## Apa yang dikerjakan

Menyiapkan 30 citra uji untuk pengukuran IoU/Dice, menghitung mutu segmentasi bila mask manual tersedia, dan mengukur kecepatan per frame.

## Kecepatan

- 22.11 ms/frame -> 45.24 fps (target >= 10 fps: tercapai)
- mesin: 12 inti CPU, resolusi sisi terpanjang 512 px

## Mutu segmentasi BELUM diukur

Mask manual belum tersedia (0 dari 30). Target IoU >= 0,85 karena itu BELUM terverifikasi dan tidak boleh dilaporkan seolah sudah diukur. Jalankan `python src/tools_buat_mask.py`.
