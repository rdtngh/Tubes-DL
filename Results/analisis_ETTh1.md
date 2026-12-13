# Evaluasi test ETTh1

Baseline, eksperimen A, dan eksperimen B memakai look-back 336 jam, horizon 96 jam, dan seed 2021. Model dipilih berdasarkan MSE validasi terendah pada setiap run. MSE dan MAE test dihitung pada tujuh kanal ETTh1 yang distandardisasi dengan statistik train, dirata-ratakan atas semua kanal, langkah prediksi, dan window yang dievaluasi.

Split test menyediakan 2.785 window. Dengan batch size 128, urutan kronologis (`shuffle=False`), dan `drop_last=True`, evaluasi memakai 21 batch penuh atau 2.688 window. Sebanyak 97 window terakhir dikeluarkan mengikuti pengaturan DataLoader resmi. [Kode DataLoader PatchTST](https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/data_provider/data_factory.py).

## Perbandingan hasil

| Run | Epoch terbaik | MSE test | MAE test | Δ MSE vs baseline | Δ MAE vs baseline | Δ MSE vs paper | Δ MAE vs paper | Sumber skor |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| PatchTST/42 (paper) | — | 0,375000 | 0,399000 | — | — | — | — | Tabel 3 |
| Baseline · MSE | 33 | 0,374118 | 0,398656 | 0,000000 | 0,000000 | −0,000882 | −0,000344 | Ringkasan training |
| A · fitur waktu siklik | 33 | 0,374967 | 0,399147 | +0,000849 | +0,000491 | −0,000033 | +0,000147 | Evaluasi ulang checkpoint |
| B · Huber loss | 33 | **0,370532** | **0,395185** | **−0,003586** | **−0,003471** | **−0,004468** | **−0,003815** | Evaluasi ulang checkpoint |

Δ adalah skor run dikurangi skor pembanding, sehingga nilai negatif berarti galat lebih rendah. Nilai paper dipublikasikan sampai tiga angka desimal. Skor baseline berasal dari `summary_baseline.json` karena checkpoint baseline tidak tersedia saat evaluasi ini. [CSV perbandingan](comparison_ETTh1.csv) · [Paper PatchTST, Tabel 3](https://arxiv.org/pdf/2211.14730#page=7).

## Interpretasi

- **Baseline** mendekati hasil PatchTST/42 untuk horizon 96. Selisih absolutnya sekitar 0,00088 untuk MSE dan 0,00034 untuk MAE.
- **Eksperimen A** menghasilkan MSE dan MAE sedikit lebih tinggi daripada baseline, sehingga hipotesis perbaikan tidak didukung pada run ini. Empat fitur siklik diproses sebagai kanal independen. Saat inferensi, model memproses setiap kanal dengan bobot yang sama tanpa mencampur representasinya. Keluaran empat kanal waktu dibuang sebelum penghitungan galat. Selama training, kanal tambahan ikut memengaruhi statistik BatchNorm yang dipakai bersama.
- **Eksperimen B** menghasilkan kedua galat terendah. Dibanding baseline, Huber loss dengan `delta=1.0` menurunkan MSE test sekitar **0,96%** dan MAE test sekitar **0,87%**. Hasil ini konsisten dengan hipotesis bahwa penalti yang tumbuh linier untuk residu besar dapat membantu, tetapi pengaruh outlier belum diukur secara terpisah.

## Galat per kanal

Arsip prediksi A dan B memuat target yang identik untuk 2.688 window test pada horizon 96. MSE dan MAE setiap kanal dihitung atas seluruh window dan langkah prediksi. Ringkasan baseline hanya menyediakan skor agregat. [Tabel galat per kanal](metrics_per_channel.csv).

- **Eksperimen B menurunkan MSE dan MAE pada enam dari tujuh kanal** dibanding A. Penurunan MSE terbesar terjadi pada HUFL (0,01360) dan MUFL (0,01247).
- **Kanal suhu oli (OT) sedikit lebih akurat pada eksperimen A.** MSE OT naik dari 0,05378 pada A menjadi 0,05405 pada B. MAE naik dari 0,17554 menjadi 0,17645.

Untuk menghitung ulang tabel dari kedua arsip prediksi lokal, jalankan `python -m src.evaluate --per-channel`. [Grafik dan perhitungan di notebook](../notebooks/main.ipynb).

Hasil mencakup satu seed, satu split, dan satu horizon. Besar peningkatan setelah mengganti seed atau horizon masih belum diketahui.
