# 06. Segmentasi dan kecepatan

Laporan ringkas notebook 06.

## Apa yang dikerjakan

Menyiapkan 30 citra uji untuk pengukuran IoU/Dice, menghitung mutu segmentasi bila mask manual tersedia, dan mengukur kecepatan per frame.

## Kecepatan

- 28.63 ms/frame -> 34.93 fps (target >= 10 fps: tercapai)
- mesin: 12 inti CPU, resolusi sisi terpanjang 512 px

## Mutu segmentasi

- IoU rata-rata 0.9092 (target >= 0.85)
- Dice rata-rata 0.9518
- citra dengan IoU >= target: 27 dari 30

## Rincian per citra

| berkas | kelas | IoU | Dice |
|---|---|---|---|
| Cholorosis_164.png | menguning | 0.8600 | 0.9247 |
| Cholorosis_179.png | menguning | 0.8563 | 0.9226 |
| Cholorosis_244.png | menguning | 0.9410 | 0.9696 |
| Cholorosis_268.png | menguning | 0.8510 | 0.9195 |
| Cholorosis_271.png | menguning | 0.9525 | 0.9757 |
| Cholorosis_45.png | menguning | 0.9479 | 0.9732 |
| Cholorosis_454.png | menguning | 0.8866 | 0.9399 |
| Cholorosis_457.png | menguning | 0.8147 | 0.8979 |
| Cholorosis_541.png | menguning | 0.9485 | 0.9736 |
| Cholorosis_65.png | menguning | 0.9402 | 0.9692 |
| Dried Leaf_100.png | kering | 0.8202 | 0.9012 |
| Dried Leaf_117.png | kering | 0.8871 | 0.9402 |
| Dried Leaf_182.png | kering | 0.8810 | 0.9367 |
| Dried Leaf_267.png | kering | 0.9120 | 0.9539 |
| Dried Leaf_345.png | kering | 0.9555 | 0.9773 |
| Dried Leaf_482.png | kering | 0.8587 | 0.9240 |
| Dried Leaf_606.png | kering | 0.8984 | 0.9465 |
| Dried Leaf_614.png | kering | 0.9452 | 0.9718 |
| Dried Leaf_615.png | kering | 0.8700 | 0.9305 |
| Dried Leaf_673.png | kering | 0.9007 | 0.9477 |
| Healthy_145.png | sehat | 0.9557 | 0.9773 |
| Healthy_190.png | sehat | 0.9613 | 0.9802 |
| Healthy_200.png | sehat | 0.9165 | 0.9565 |
| Healthy_202.png | sehat | 0.9552 | 0.9771 |
| Healthy_206.png | sehat | 0.9602 | 0.9797 |
| Healthy_418.png | sehat | 0.9266 | 0.9619 |
| Healthy_437.png | sehat | 0.9566 | 0.9778 |
| Healthy_593.png | sehat | 0.9548 | 0.9769 |
| Healthy_623.png | sehat | 0.9547 | 0.9768 |
| Healthy_7.png | sehat | 0.8080 | 0.8938 |
