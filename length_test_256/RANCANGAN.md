# Rancangan uji panjang teks: 256 token

Dibekukan 26 Desember 2026, sebelum skrip dijalankan pada data asli. Yang sudah diketahui: hasil uji perluasan pada 64 token (Tabel 19 naskah) dan jumlah teks yang terpotong.

## Pertanyaan
1. Pada TyDiQA-ID NLI, apakah encoder tetap di sekitar tebakan acak bila hipotesis tidak lagi terpotong?
2. Pada TyDiQA-ID NLI dan IndoNews, apakah arah reaksi terhadap penghapusan teks kembar berubah dibanding uji 64 token?

## Data dan model
- TyDiQA-ID NLI dan IndoNews, revisi yang dipin.
- Baris latih (4.000) dan baris uji (paling banyak 2.000) sama dengan uji perluasan, seed 1 sampai 3.
- IndoBERT dan XLM-R dengan revisi yang ditulis skrip. TF-IDF dihitung ulang pada baris yang sama.
- Yang berubah hanya masukan encoder: batas 256 token, dan premis serta hipotesis dikirim sebagai pasangan memakai pemisah bawaan tokenizer. Laju belajar, epoch, dan ukuran batch tetap.
- 24 pelatihan encoder: 2 dataset x 2 model x 3 seed x 2 kondisi. Perkiraan 2,5 sampai 3 jam GPU.

## Ukuran
- Macro-F1 dan akurasi dengan semua data latih, per seed.
- Reaksi: F1 tanpa kembar dikurangi F1 dengan kembar, per seed, rata-rata, dan selang 95% dari 2.000 bootstrap kelompok teks uji (seed tetap).

## Arti tiap hasil

| Hasil | Yang ditulis di naskah |
|---|---|
| Rata-rata macro-F1 TyDiQA pada 256 token melewati 0,55 untuk suatu encoder | Hasil 64 token pada encoder itu disebut akibat masukan yang terpotong, dan reaksi 256 token yang dibahas |
| Tetap di bawah 0,55 | Pemotongan bukan satu-satunya sebab, dan sel itu tetap tidak ditafsirkan |
| Reaksi IndoNews atau TyDiQA berubah tanda, dengan selang yang tidak memuat nol | Dilaporkan sebagai hasil yang bergantung pada batas panjang |
| Reaksi tidak berubah tanda, atau selang memuat nol | Dilaporkan apa adanya sebagai pemeriksaan ketahanan |

Batas 0,55 adalah pilihan kami untuk soal dua kelas, bukan ambang baku.

## Aturan
- Semua pelatihan dilaporkan, termasuk yang gagal. Tidak ada seed yang ditambah atau diganti karena hasilnya.
- Hasil 64 token tetap ditampilkan dan tidak digabung.
- Batas panjang dan cara memasangkan teks berubah bersamaan, jadi pengaruh masing-masing tidak dipisahkan. Revisi IndoBERT juga memakai yang dipin, sedangkan uji perluasan memakai revisi lain.
- Topik keuangan dan Google Play tidak diulang karena paling banyak 3% soalnya melewati 64 token. Twitter juga terpotong (19,5% untuk IndoBERT, 33,4% untuk XLM-R), tetapi tidak dimasukkan supaya biaya GPU tetap sekitar 3 jam. Ini batasan yang ditulis di naskah.
- Pada 256 token, 5,8% sampai 7,0% soal TyDiQA dan 37% sampai 50% soal IndoNews masih melewati batas. Pada TyDiQA yang dipotong lebih dulu adalah teks terpanjang, yaitu premis.
