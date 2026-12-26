# Rancangan uji tambahan: topik keuangan

Dibekukan 25 Desember 2026, sebelum skrip dijalankan pada data asli. Yang sudah diketahui saat menulis rancangan ini: hasil uji lama (seed 1 sampai 3, 2.000 baris uji) dan jumlah baris hasil audit. Tidak ada hasil dari seed 11 sampai 30.

## Pertanyaan
Pada dataset topik keuangan, apakah IndoBERT dan TF-IDF tetap bereaksi berbeda terhadap penghapusan teks kembar, bila jumlah teks unik dan komposisi kelas data latih disamakan?

**Hipotesis:** selisih reaksi (IndoBERT dikurangi TF-IDF) lebih besar dari nol, searah dengan uji lama (+0,0333 [0,0089; 0,0576]). Uji dibaca dua arah.

## Data dan model
- Dataset, revisi, pendeteksi teks kembar (kosinus 0,9), dan resep kedua model sama dengan uji utama. IndoBERT memakai revisi yang dipin (7270394e).
- Data latih 4.000 baris per pelatihan. Data uji **semua 5.097 baris**, bukan 2.000 seperti uji lama.
- 20 seed baru, 11 sampai 30. Seed 1 sampai 3 tidak dipakai lagi.

## Dua cara mengambil data latih
1. **Terkontrol (utama).** Kedua kondisi memakai teks yang semuanya unik dan berbagi baris dasar yang sama. Bedanya hanya baris yang ditukar: sampai 352 teks kembar diganti teks bukan kembar dari kelas yang sama. Angka 352 adalah perkiraan jumlah baris kembar dalam 4.000 baris acak (4.000 x 1.048 / 11.893). Jadi jumlah baris, jumlah teks unik, dan jumlah tiap kelas persis sama. Bila suatu kelas kehabisan pengganti, baris kembar itu dilewati, dan jumlah yang benar-benar ditukar dilaporkan.
2. **Seperti uji lama (pembanding).** Pengambilan acak dari semua baris dan dari baris bukan kembar, tanpa penyamaan.

Total 160 pelatihan: 20 seed x 2 cara x 2 kondisi x 2 model.

## Ukuran
- **Utama:** rata-rata atas 20 seed dari selisih reaksi macro-F1 pada cara terkontrol, semua 5.097 baris. Reaksi = F1 tanpa kembar dikurangi F1 dengan kembar.
- **Selang 95%:** bootstrap 2.000 kali yang mengambil ulang seed dan kelompok teks uji sekaligus, sama untuk semua model dan kondisi.
- **Kedua:** reaksi tiap model sendiri pada cara terkontrol, memakai selang 97,5% karena ada dua uji.
- **Deskriptif saja:** cara lama, 3.097 baris uji yang belum pernah dipakai untuk IndoBERT, dan SD antar-seed.

## Arti tiap hasil dan yang akan ditulis

| Selang 95% ukuran utama | Arti | Yang ditulis di naskah |
|---|---|---|
| Seluruhnya di atas nol | Perbedaan bertahan | Perbedaan pada dataset ini tetap ada setelah komposisi disamakan, beserta besarnya. Bila rata-ratanya di bawah 0,01, disebut kecil |
| Seluruhnya di dalam -0,01 sampai +0,01 dan memuat nol | Tidak ada perbedaan yang berarti | Temuan lama kemungkinan berasal dari sampel atau seed. Klaim "model bereaksi berbeda" dicabut dari abstrak dan kesimpulan |
| Memuat nol, tetapi lebih lebar dari itu | Belum bisa disimpulkan | Temuan lama tidak terkonfirmasi. Klaimnya diturunkan menjadi pengamatan awal dan bukan pesan utama |
| Seluruhnya di bawah nol | Arahnya terbalik | Ditulis sebagai bertentangan dengan uji lama, dan klaim lama dicabut |

Kata "berlawanan arah" hanya dipakai bila selang 97,5% IndoBERT seluruhnya di atas nol dan selang TF-IDF seluruhnya di bawah nol. Bila temuan melemah, pesan utama naskah bertumpu pada audit 17 dataset, label bertentangan, penilaian manusia, dan pembagian data bersih.

## Aturan
- Semua pelatihan dilaporkan. Tidak ada seed yang ditambah, diganti, atau diulang karena hasilnya. Pengulangan hanya bila mesin berhenti, dan pelatihan yang sudah selesai tidak diulang.
- Pelatihan yang gagal (prediksi berisi kurang dari 3 kelas) tetap masuk ukuran utama. Hasil tanpa seed itu dilaporkan terpisah.
- Hasil uji ini tidak digabung dengan uji lama. Uji lama tetap ditampilkan.
- Bila jumlah teks kembar berbeda dari audit (839 baris uji, 1.048 baris latih), hal itu diperiksa dan dilaporkan sebelum hasilnya dipakai.
- Perubahan rancangan setelah tanggal ini dicatat di bawah beserta alasannya.

## Batas
Uji ini menyangkut satu dataset dan satu model bahasa. Teks kembar ditentukan dari kemiripan huruf. Komposisi topik di dalam kelas tidak ikut disamakan, begitu pula panjang teks. Batas 0,01 adalah pilihan kami, bukan ambang baku.

## Perubahan setelah dibekukan
Belum ada.
