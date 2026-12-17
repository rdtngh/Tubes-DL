# Peta Paper ke Kode (PAPER_TO_CODE)

Dokumen ini memetakan setiap bagian paper **"A Time Series is Worth 64 Words: Long-term Forecasting with Transformers"** (Nie et al., ICLR 2023, [arXiv:2211.14730](https://arxiv.org/abs/2211.14730)) ke fungsi atau kelas di repositori ini. Nomor baris mengacu pada tag `v1.0`. Varian yang direproduksi adalah **PatchTST/42** (L = 336, P = 16, S = 8) pada **ETTh1** dengan horizon **T = 96**.

## 1. Alur model

Gambar 1(b) paper (Transformer backbone untuk *supervised*) diterjemahkan oleh `PatchTST.forward` di `src/model.py` baris 247.

| Langkah | Bentuk tensor | Kode |
|---|---|---|
| Masukan `x` | (B, 336, 7) | `PatchTST.forward`, baris 248 |
| Instance norm | (B, 336, 7) | `RevIN.normalize`, baris 62 |
| Pisah kanal (*channel independence*) | (B, 7, 336) | `permute`, baris 257 |
| Patching | (B, 7, 42, 16) | `Patching.forward`, baris 89 |
| Gabung kanal ke batch | (B·7, 42, 16) | `reshape`, baris 260 |
| Proyeksi + posisi | (B·7, 42, 16 → D) | `PatchEmbedding.forward`, baris 107 |
| Transformer encoder (3 layer) | (B·7, 42, D) | `Encoder.forward`, baris 202 |
| Flatten + linear head | (B, 7, 96) | `FlattenHead.forward`, baris 216 |
| Denormalisasi | (B, 96, 7) | `RevIN.denormalize`, baris 71 |

## 2. Bagian 3.1 Model Structure

| Bagian paper | Isi di paper | Kode | Catatan |
|---|---|---|---|
| Forward Process | Deret multivariat dipecah menjadi M deret univariat. Setiap deret masuk ke backbone yang sama secara independen. | `PatchTST.forward` (`src/model.py`, baris 256 sampai 264) | Kanal digabung ke dimensi batch (B·M), sehingga satu set bobot dipakai semua kanal. |
| Patching | N = ⌊(L − P) / S⌋ + 2. Nilai terakhir diulang S kali di ujung sebelum patching. | `count_patches` (baris 77) dan `Patching` (baris 82) | Untuk L = 336, P = 16, S = 8 menghasilkan N = 42. Padding memakai `F.pad(..., mode="replicate")`, baris 93. |
| Transformer Encoder: proyeksi | x_d = W_p x_p + W_pos, dengan W_p ∈ R^(D×P) dan W_pos ∈ R^(D×N) | `PatchEmbedding` (baris 97) | W_p adalah `nn.Linear(P, D)`. W_pos disimpan sebagai (N, D), yaitu transpos dari penulisan paper. Inisialisasi uniform(−0,02; 0,02). |
| Transformer Encoder: attention | O_h = Softmax(Q_h K_h^T / √d_k) V_h untuk setiap head | `MultiHeadAttention.forward` (baris 132) | `scores` dihitung di baris 138 dan softmax di baris 141. Skala 1/√d_k ada di baris 120. |
| Residual attention | Tidak dijelaskan di paper. Dipakai di kode resmi. | `MultiHeadAttention.forward` baris 139 dan `Encoder.forward` baris 205 | Skor attention layer sebelumnya ditambahkan ke layer berikutnya (`residual_attention=True`). |
| BatchNorm, feed forward, residual | Blok attention dilengkapi BatchNorm, feed forward network, dan koneksi residual. | `TokenBatchNorm` (baris 149), `FeedForward` (baris 162), `EncoderLayer` (baris 176) | Susunan *post-norm*: `norm(x + sublayer(x))`, baris 191 dan 192. |
| Flatten layer with linear head | z ∈ R^(D×N) diratakan lalu dipetakan ke T nilai prediksi. | `FlattenHead` (baris 210) | Linear berukuran D·N → T. Sumbu ditukar dahulu (baris 219) agar urutan flatten sama dengan paper dan kode resmi. |
| Loss Function | MSE per kanal, dirata-ratakan atas M kanal. | `make_loss` (`src/train.py`, baris 39) | `nn.MSELoss()` merata-ratakan semua elemen (B, T, M), setara dengan rata-rata MSE per kanal. |
| Instance Normalization | Setiap deret dinormalkan (rata-rata 0, simpangan baku 1) sebelum patching. Rata-rata dan simpangan baku dikembalikan ke keluaran. | `RevIN` (`src/model.py`, baris 51) | `normalize` di baris 62 dan `denormalize` di baris 71. Statistik dihitung per sampel dan per kanal pada sumbu waktu. |

Bagian **3.2 Representation Learning** (pelatihan *self-supervised* dengan masking patch) tidak diimplementasikan, karena target reproduksi adalah Tabel 3 (varian *supervised*).

## 3. Bagian 4.1 Eksperimen: data dan protokol

| Hal di paper | Kode | Catatan |
|---|---|---|
| Dataset ETTh1 (Tabel 2): 17.420 baris, 7 variabel | `download_etth1` (`src/data.py`, baris 57) dan `load_and_validate` (baris 75) | Validasi kolom, jumlah baris, nilai kosong, dan keberurutan stempel waktu per jam. |
| Pembagian data 12 / 4 / 4 bulan | `split_borders` (baris 102) | 8.640, 2.880, dan 2.880 baris. Val dan test dimulai L baris lebih awal agar target pertama jatuh di awal periode. |
| Normalisasi z-score dari data latih | `StandardScaler` (baris 119) | `fit` hanya pada data latih, `transform` untuk semua split. |
| Sliding window: masukan L = 336, target T = 96 | `ETTh1Dataset` (baris 163) | 8.209, 2.785, dan 2.785 window. |
| Pengaturan DataLoader | `get_dataloaders` (baris 223) | Batch 128. Train dan val `shuffle=True`, test `shuffle=False`, semua `drop_last=True`, mengikuti kode resmi. Evaluasi test memakai 21 batch = 2.688 window. |
| Metrik MSE dan MAE pada data ternormalisasi | `mse` dan `mae` (`src/utils.py`, baris 49 dan 53) dipakai oleh `evaluate` (`src/train.py`, baris 51) | Dihitung pada skala terstandardisasi, sama dengan paper. |
| Optimizer dan jadwal learning rate | `torch.optim.Adam` (`src/train.py`, baris 82) dan `adjust_learning_rate` (`src/utils.py`, baris 34) | Jadwal `type3`: lr tetap 2 epoch pertama, lalu dikalikan 0,9 tiap epoch. |
| Pemilihan model dan pengujian | `train` (`src/train.py`, baris 67) | Checkpoint dipilih dari val MSE (baris 107 sampai 109), lalu dimuat untuk evaluasi test (baris 119 sampai 121). Data test tidak dipakai untuk memilih model. |
| Target Tabel 3 (T = 96: MSE 0,375 dan MAE 0,399) | `summary_*.json`, `src/evaluate.py` (`compare_runs`, baris 52) | Tabel perbandingan ditulis ke `Results/comparison_ETTh1.csv`. |

## 4. Hyperparameter

Nilai baseline ada di `BASE_CONFIG` (`src/config.py`, baris 18), disamakan dengan skrip resmi `etth1.sh` untuk PatchTST/42.

| Parameter | Nilai | Kunci config |
|---|---|---|
| Look-back L | 336 | `seq_len` |
| Horizon T | 96 | `pred_len` |
| Panjang patch P | 16 | `patch_len` |
| Stride S | 8 | `stride` |
| Jumlah layer encoder | 3 | `e_layers` |
| Jumlah head H | 4 | `n_heads` |
| Dimensi model D | 16 | `d_model` |
| Dimensi feed forward | 128 | `d_ff` |
| Dropout | 0,3 | `dropout` |
| Batch size | 128 | `batch_size` |
| Learning rate | 1e-4 | `lr` |
| Epoch maksimum | 100 | `epochs` |
| Seed | 2021 | `seed` |
| Jumlah parameter terlatih | 81.728 | dicetak oleh `count_params` |

Satu perbedaan disengaja dari skrip resmi: `patience` bernilai 20 (resmi 100) agar pelatihan di Colab atau CPU tidak terlalu lama.

## 5. Eksperimen tambahan

Dua eksperimen mengubah tepat satu aspek dari baseline. Fungsi `get_experiment_config` (`src/config.py`, baris 107) menolak konfigurasi jika ada parameter lain yang ikut berubah.

| Kode | Perubahan | Kode yang terlibat |
|---|---|---|
| A | Empat kanal siklik (sin dan cos untuk jam dan hari dalam minggu), `enc_in` 7 → 11. Loss dan evaluasi hanya pada 7 kanal pertama. | `make_time_features` (`src/data.py`, baris 142) dan `forward_targets` (`src/train.py`, baris 45) |
| B | Huber loss (δ = 1,0) sebagai pengganti MSE. | `make_loss` (`src/train.py`, baris 39) |

## 6. Hasil dan capaian (ETTh1, T = 96, seed 2021)

| Run | Test MSE | Test MAE | Capaian MSE (hasil ÷ paper) | Capaian MAE (hasil ÷ paper) |
|---|---|---|---|---|
| Paper (PatchTST/42) | 0,375 | 0,399 | - | - |
| Baseline | 0,3741 | 0,3987 | 99,8% | 99,9% |
| Eksperimen A (fitur waktu) | 0,3750 | 0,3991 | 100,0% | 100,0% |
| Eksperimen B (Huber loss) | 0,3705 | 0,3952 | 98,8% | 99,0% |

Karena MSE dan MAE adalah ukuran galat (semakin kecil semakin baik), selisih terhadap paper tidak lebih dari 1,2% pada arah mana pun, sehingga seluruh run berada di atas ambang 95%.

## 7. Yang tidak dikerjakan

- Pelatihan *self-supervised* (Bagian 3.2 dan 4.2 paper).
- Varian PatchTST/64 (L = 512) dan horizon T = 192, 336, 720. Percobaan dibatasi pada T = 96.
- Studi ablasi pada Bagian 4.3 paper.
- Hanya satu *seed* (2021), sehingga belum ada rata-rata atau simpangan baku antar seed.

## 8. Cara mereproduksi

```bash
pip install -r requirements.txt
python -m src.data                  # cek data: train=8209 val=2785 test=2785
python -m src.train                 # baseline
python -m src.train --exp A         # eksperimen A
python -m src.train --exp B         # eksperimen B
python -m src.evaluate --source summary   # tabel perbandingan
```
