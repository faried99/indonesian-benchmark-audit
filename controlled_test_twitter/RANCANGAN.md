# Rancangan uji terkontrol kedua: Twitter

Dibekukan 26 Desember 2026, sebelum skrip dijalankan pada data asli.

Yang sudah diketahui saat menulis rancangan ini:
- Hasil uji terkontrol topik keuangan: selisih +0,0393 [0,0258; 0,0534].
- Hasil uji lama di Twitter dengan 3 seed, 64 token, dan komposisi yang tidak disamakan: selisih +0,0034 [-0,0106; 0,0173].
- 19,5% teks uji Twitter melewati 64 token.

Tidak ada hasil dari seed 11 sampai 30 pada Twitter.

## Pertanyaan
Apakah perbedaan reaksi IndoBERT dan TF-IDF terhadap penghapusan teks kembar, yang terlihat pada topik keuangan, juga ada di Twitter bila jumlah teks unik dan komposisi kelas disamakan?

Tidak ada arah yang diduga, karena uji lama di Twitter tidak menunjukkan perbedaan. Uji dibaca dua arah.

## Data dan model
- `KidzRizal/twitter-sentiment-analysis`, revisi yang dipin, tiga kelas. Pendeteksi teks kembar (kosinus 0,9) dan resep kedua model sama dengan uji topik keuangan, IndoBERT revisi 7270394e.
- Data latih 4.000 baris per pelatihan. Data uji semua 2.008 baris. Dari jumlah itu, 2.000 sudah dipakai di uji lama, jadi yang baru adalah seed dan cara pengambilan data latih, bukan soal ujinya.
- 20 seed, 11 sampai 30.
- **Satu perbedaan dari topik keuangan:** batas 128 token, bukan 64, supaya lebih sedikit teks yang terpotong. Bagian teks yang masih terpotong dilaporkan skrip.

## Dua cara mengambil data latih
1. **Terkontrol (utama).** Sama dengan topik keuangan: baris dasar dipakai bersama, dan sampai 305 teks kembar ditukar dengan teks bukan kembar dari kelas yang sama. Angka 305 berasal dari 4.000 x 613 / 8.030. Jumlah yang benar-benar ditukar dilaporkan.
2. **Tanpa penyamaan (pembanding).**

Total 160 pelatihan: 20 seed x 2 cara x 2 kondisi x 2 model. Perkiraan 5 jam GPU.

## Ukuran
- **Utama:** rata-rata atas 20 seed dari selisih reaksi macro-F1 (IndoBERT dikurangi TF-IDF) pada cara terkontrol. Selang 95% dari 2.000 bootstrap atas seed dan kelompok teks uji sekaligus.
- **Kedua:** reaksi tiap model pada cara terkontrol, selang 97,5%.
- **Deskriptif saja:** cara tanpa penyamaan dan SD antar-seed.

## Arti tiap hasil dan yang akan ditulis

| Selang 95% ukuran utama | Yang ditulis di naskah |
|---|---|
| Seluruhnya di atas nol | Perbedaan searah terlihat pada dua dataset, beserta besarnya. Bila rata-ratanya di bawah 0,01, disebut kecil |
| Seluruhnya di dalam -0,01 sampai +0,01 dan memuat nol | Perbedaan tidak terlihat di Twitter, jadi reaksi model bergantung pada dataset |
| Memuat nol, tetapi lebih lebar dari itu | Belum bisa disimpulkan untuk Twitter. Klaim tetap terbatas pada topik keuangan |
| Seluruhnya di bawah nol | Arahnya terbalik di Twitter, dan perbedaan tidak digeneralisasi |

Apa pun hasilnya, uji ini masuk ke naskah dan abstrak disesuaikan. Hasil dua dataset tidak digabung menjadi satu angka, dan dua dataset tidak cukup untuk menyimpulkan perilaku umum kedua model.

## Aturan
- Semua pelatihan dilaporkan. Tidak ada seed yang ditambah, diganti, atau diulang karena hasilnya. Pengulangan hanya bila mesin berhenti, dan pelatihan yang sudah selesai tidak diulang.
- Pelatihan gagal (semua prediksi satu kelas) tetap masuk ukuran utama. Hasil tanpa seed itu dilaporkan terpisah.
- Bila jumlah teks kembar berbeda dari audit (262 baris uji, 613 baris latih), hal itu diperiksa sebelum hasilnya dipakai.
- Uji lama tetap ditampilkan dan tidak digabung.

## Batas
Teks kembar ditentukan dari kemiripan huruf. Panjang teks dan topik di dalam kelas tidak ikut disamakan. Karena batas token berbeda, besar selisih di kedua dataset tidak dibandingkan langsung. Batas 0,01 adalah pilihan kami.

## Perubahan setelah dibekukan
Belum ada.
