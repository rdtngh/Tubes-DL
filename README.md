# Tubes-DL: Reimplementasi PatchTST pada ETTh1

Tugas Besar **Pembelajaran Mendalam (IF25-40401)**, Teknik Informatika, Institut Teknologi Sumatera (ITERA), 2026.

Repositori ini mereproduksi paper **"A Time Series is Worth 64 Words: Long-term Forecasting with Transformers"** (Nie et al., ICLR 2023, [arXiv:2211.14730](https://arxiv.org/abs/2211.14730)) pada dataset **ETTh1**, lalu menjalankan eksperimen tambahan. Kode resmi penulis dipakai sebagai rujukan: [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST).

## Anggota

| No | Nama | NIM |
|----|------|-----|
| 1 | Raditya Alrasyid Nugroho | 123140125 |
| 2 | Bening Apni Prameswari | 123140089 |
| 3 | Abel Fortino | 123140111 |
| 4 | Gilang Surya Agung | 123140187 |
| 5 | Prima Agusta Sembiring | 123140119 |

## Video presentasi

Penjelasan tugas besar: [youtu.be/rn87fUJdM7I](https://youtu.be/rn87fUJdM7I)

## Ringkasan paper

PatchTST memakai dua ide utama:

1. **Patching**: deret waktu dipotong menjadi patch (panjang `P`, stride `S`) dan tiap patch menjadi satu token Transformer. Jumlah token turun dari `L` menjadi sekitar `L/S`.
2. **Channel-independence**: tiap kanal diproses sebagai deret univariat terpisah, tetapi semua kanal berbagi bobot Transformer yang sama.

Alur model: Instance Norm (RevIN) -> Patching -> Linear projection + positional encoding -> Transformer encoder -> Flatten + Linear head -> prediksi. Loss yang dipakai adalah MSE.

## Dataset dan protokol

- **ETTh1**: 17.420 timestep per jam, 7 fitur (`HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`).
- Split berdasarkan waktu, sama dengan kode resmi: 12 bulan train (8.640 baris), 4 bulan validasi (2.880), 4 bulan test (2.880).
- Normalisasi z-score dengan mean dan std dari **data train saja**.
- Metrik MSE dan MAE dihitung pada data yang sudah dinormalisasi, sama seperti paper.
- Setelan dasar: look-back `L = 336`, prediction length `T` ∈ {96, 192, 336, 720}.
- Dataset diunduh otomatis dari [ETDataset](https://github.com/zhouhaoyi/ETDataset) ke folder `data/` saat pertama kali dijalankan.

### Target reproduksi (Tabel 3 paper, ETTh1, PatchTST/42)

| T | MSE | MAE |
|---|-----|-----|
| 96 | 0,375 | 0,399 |
| 192 | 0,414 | 0,421 |
| 336 | 0,431 | 0,436 |
| 720 | 0,449 | 0,466 |

## Struktur repositori

```
Tubes-DL/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py      # seed, device, folder, hyperparameter
│   ├── utils.py       # fungsi bantu
│   ├── data.py        # pipeline data ETTh1 (+ fitur waktu, eksperimen A)
│   ├── model.py       # arsitektur PatchTST
│   ├── train.py       # training (+ Huber loss, eksperimen B)
│   └── evaluate.py    # evaluasi test dan perbandingan dengan paper
├── notebooks/
│   └── main.ipynb     # data, model, training, dan evaluasi
└── Results/           # log training, tabel perbandingan, dan analisis
```

## Cara menjalankan

Instalasi dependensi:

```bash
pip install -r requirements.txt
```

Uji pipeline data (mengunduh ETTh1 bila belum ada, lalu mencetak ukuran split dan bentuk batch):

```bash
python -m src.data
```

Keluaran yang benar untuk `seq_len=336`, `pred_len=96`: `train=8209 val=2785 test=2785`.

Contoh pemakaian di kode lain:

```python
from src.data import get_dataloaders

train_loader, val_loader, test_loader, scaler = get_dataloaders(
    seq_len=336, pred_len=96, batch_size=128, use_time_features=False
)
```

Untuk membuat tabel dari ringkasan training yang tersedia di Git, jalankan dari root repo.

```bash
python -m src.evaluate --source summary
```

`python -m src.evaluate` memakai checkpoint lokal jika tersedia dan memakai ringkasan training untuk run lainnya. Tabel ditulis ke [Results/comparison_ETTh1.csv](Results/comparison_ETTh1.csv). [Analisis hasil test](Results/analisis_ETTh1.md).

Untuk menjalankan [notebook utama](notebooks/main.ipynb), pasang dependensi notebook dengan `pip install jupyter matplotlib`. Notebook menampilkan bentuk data dan keluaran model, hasil test, serta kurva validasi. Ubah `RUN_TRAINING` menjadi `True` untuk melatih ulang ketiga run dan mengevaluasinya di `Results/reproduksi/`.

## Eksperimen

| Kode | Eksperimen | Perubahan dari Baseline | Hipotesis | Status |
|------|------------|-------------------------|-----------|--------|
| Baseline | PatchTST sesuai paper, loss MSE | - | Mereproduksi hasil Tabel 3 paper (`MSE 0,375`, `MAE 0,399`) pada `ETTh1` (`T=96`). | selesai (`MSE 0,3741`, `MAE 0,3987`) |
| A | Penambahan fitur waktu (`--exp A`) | `use_time_features=True` (`enc_in: 7 -> 11`) | Penambahan 4 kanal siklik (`sin`/`cos` jam dan hari dalam minggu) membantu model menangkap pola periodik harian/mingguan sehingga menurunkan error prediksi. | selesai (`MSE 0,3750`, `MAE 0,3991`) |
| B | Huber loss pengganti MSE (`--exp B`) | `loss="huber"`, `huber_delta=1.0` | Huber loss mengurangi sensitivitas gradien terhadap lonjakan/outlier dibanding MSE sehingga generalisasi lebih stabil (terutama pada MAE). | selesai (`MSE 0,3705`, `MAE 0,3952`) |
| C | Variasi patch length `P` dan stride `S` | `patch_len`, `stride` | Menguji sensitivitas panjang konteks lokal terhadap akurasi dan efisiensi. | opsional |

## Peta paper ke kode

Peta antara bagian paper dan kode ada di [PAPER_TO_CODE.md](PAPER_TO_CODE.md).

## Lisensi dan sitasi

Kode resmi PatchTST berlisensi Apache-2.0. Jika memakai repositori ini, sitasi paper aslinya:

> Y. Nie, N. H. Nguyen, P. Sinthong, J. Kalagnanam. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.* ICLR 2023.
