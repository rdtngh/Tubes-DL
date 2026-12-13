"""Tahap 1: pipeline data ETTh1 (+ fitur waktu opsional, eksperimen A).

Alur (urutannya penting, jangan dibolak-balik):
    1. download_etth1()        -> pastikan file CSV ada (unduh bila belum)
    2. load_and_validate()     -> baca CSV, cek kolom / NaN / urutan waktu
    3. split berdasarkan waktu -> train 12 bulan | val 4 bulan | test 4 bulan
    4. StandardScaler          -> mean/std dihitung dari TRAIN saja
    5. (opsional) fitur waktu  -> sin/cos jam dan hari dalam minggu
    6. ETTh1Dataset            -> sliding window (x: seq_len langkah, y: pred_len langkah)
    7. get_dataloaders()       -> DataLoader train / val / test

Protokol split dan normalisasi sengaja sama dengan kode resmi PatchTST/Autoformer
supaya angka MSE/MAE bisa dibandingkan dengan Tabel 3 paper (MSE dihitung pada data
yang sudah distandardisasi, bukan pada skala asli).

Kontrak untuk anggota lain:
    x : float32 [seq_len, n_channels]   (n_channels = 7, atau 7 + 4 bila fitur waktu aktif)
    y : float32 [pred_len, 7]           (selalu hanya 7 fitur asli ETTh1)
    Jadi bila fitur waktu aktif, model boleh menerima 11 kanal tetapi loss dan
    evaluasi hanya pada 7 kanal pertama (lihat Dataset.n_targets).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

# --------------------------------------------------------------------------- #
# Konstanta dataset
# --------------------------------------------------------------------------- #
ETTH1_URL = (
    "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
)
DEFAULT_CSV = Path("data") / "ETTh1.csv"

EXPECTED_COLUMNS = ["date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
EXPECTED_ROWS = 17420  # Tabel 2 paper: ETTh1 punya 17420 timestep, 7 fitur

# Split resmi ETTh1 (1 bulan = 30 hari x 24 jam). Hanya 14400 baris pertama yang
# dipakai; sisa baris tidak dipakai, sama seperti kode resmi.
N_TRAIN = 12 * 30 * 24  # 8640
N_VAL = 4 * 30 * 24  # 2880
N_TEST = 4 * 30 * 24  # 2880

N_TARGETS = 7  # jumlah fitur asli yang diprediksi


# --------------------------------------------------------------------------- #
# 1. Unduh
# --------------------------------------------------------------------------- #
def download_etth1(
    csv_path: Path | str = DEFAULT_CSV, url: str = ETTH1_URL, force: bool = False
) -> Path:
    """Unduh ETTh1.csv bila belum ada. Mengembalikan path file."""
    csv_path = Path(csv_path)
    if csv_path.exists() and not force:
        return csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".tmp")
    print(f"[data] mengunduh ETTh1 dari {url}")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(csv_path)  # rename di akhir: file setengah jadi tidak tertinggal
    return csv_path


# --------------------------------------------------------------------------- #
# 2. Baca + validasi
# --------------------------------------------------------------------------- #
def load_and_validate(csv_path: Path | str = DEFAULT_CSV) -> pd.DataFrame:
    """Baca CSV lalu cek integritasnya. Melempar ValueError bila ada yang salah."""
    df = pd.read_csv(csv_path)

    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Kolom tidak sesuai. Diharapkan {EXPECTED_COLUMNS}, dapat {list(df.columns)}"
        )
    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Jumlah baris {len(df)} != {EXPECTED_ROWS}; split tidak akan sama dengan paper"
        )
    if df.isna().any().any():
        raise ValueError("Ada nilai NaN pada data")

    dates = pd.to_datetime(df["date"])
    steps = dates.diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise ValueError("Timestamp tidak berurutan per 1 jam (ada loncat atau duplikat)")

    df["date"] = dates
    return df


# --------------------------------------------------------------------------- #
# 3. Split berdasarkan waktu
# --------------------------------------------------------------------------- #
def split_borders(seq_len: int) -> dict:
    """Batas (awal, akhir) tiap split pada array data.

    Val dan test dimulai `seq_len` baris lebih awal: window pertama membutuhkan
    `seq_len` langkah konteks, sehingga target pertamanya tepat jatuh di awal
    periode val/test. Konteks itu hanya data masa lalu, jadi tidak ada kebocoran.
    """
    return {
        "train": (0, N_TRAIN),
        "val": (N_TRAIN - seq_len, N_TRAIN + N_VAL),
        "test": (N_TRAIN + N_VAL - seq_len, N_TRAIN + N_VAL + N_TEST),
    }


# --------------------------------------------------------------------------- #
# 4. Normalisasi
# --------------------------------------------------------------------------- #
class StandardScaler:
    """z-score per kolom. fit() hanya boleh dipanggil dengan data TRAIN."""

    def __init__(self) -> None:
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "StandardScaler":
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0)
        self.std = np.where(self.std < 1e-8, 1.0, self.std)  # hindari bagi nol
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean


# --------------------------------------------------------------------------- #
# 5. Fitur waktu (eksperimen A)
# --------------------------------------------------------------------------- #
def make_time_features(dates: pd.Series) -> np.ndarray:
    """4 kanal siklik: sin/cos jam dalam hari, sin/cos hari dalam minggu.

    Pakai sin/cos agar 23:00 dan 00:00 berdekatan (jam 23 -> 0 tidak loncat).
    Nilainya sudah di [-1, 1], jadi tidak perlu di-scaler. Bentuk: [T, 4].
    """
    dt = pd.DatetimeIndex(dates)
    hour = dt.hour.to_numpy()
    dow = dt.dayofweek.to_numpy()
    feats = [
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7),
        np.cos(2 * np.pi * dow / 7),
    ]
    return np.stack(feats, axis=1).astype(np.float32)


# --------------------------------------------------------------------------- #
# 6. Dataset sliding window
# --------------------------------------------------------------------------- #
class ETTh1Dataset(Dataset):
    """Sliding window stride 1.

    Sampel ke-i:
        x = data[i : i + seq_len]                         -> [seq_len, n_channels]
        y = data[i + seq_len : i + seq_len + pred_len, :7] -> [pred_len, 7]
    Jumlah sampel = len(data) - seq_len - pred_len + 1.
    """

    def __init__(self, data: np.ndarray, seq_len: int, pred_len: int) -> None:
        if len(data) < seq_len + pred_len:
            raise ValueError("Data terlalu pendek untuk satu window")
        self.data = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_channels = data.shape[1]
        self.n_targets = N_TARGETS

    def __len__(self) -> int:
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_end = idx + self.seq_len
        x = self.data[idx:x_end]
        y = self.data[x_end : x_end + self.pred_len, : self.n_targets]
        return x, y


# --------------------------------------------------------------------------- #
# 7. Rakit semuanya
# --------------------------------------------------------------------------- #
def build_datasets(
    csv_path: Path | str = DEFAULT_CSV,
    seq_len: int = 336,
    pred_len: int = 96,
    use_time_features: bool = False,
    download: bool = True,
) -> Tuple[dict, StandardScaler]:
    """Kembalikan ({'train','val','test': ETTh1Dataset}, scaler)."""
    if download:
        download_etth1(csv_path)
    df = load_and_validate(csv_path)

    values = df[EXPECTED_COLUMNS[1:]].to_numpy(dtype=np.float32)  # [17420, 7]
    borders = split_borders(seq_len)

    # Scaler hanya melihat TRAIN -> val/test tidak bocor ke statistik normalisasi.
    train_start, train_end = borders["train"]
    scaler = StandardScaler().fit(values[train_start:train_end])
    values = scaler.transform(values).astype(np.float32)

    if use_time_features:
        values = np.concatenate([values, make_time_features(df["date"])], axis=1)

    datasets = {}
    for name, (start, end) in borders.items():
        datasets[name] = ETTh1Dataset(values[start:end], seq_len, pred_len)
    return datasets, scaler


def get_dataloaders(
    csv_path: Path | str = DEFAULT_CSV,
    seq_len: int = 336,
    pred_len: int = 96,
    batch_size: int = 128,
    use_time_features: bool = False,
    num_workers: int = 0,
    seed: int = 2021,
    download: bool = True,
):
    """Entry point untuk train.py / notebook.

    Return: (train_loader, val_loader, test_loader, scaler)
    """
    datasets, scaler = build_datasets(
        csv_path, seq_len, pred_len, use_time_features, download
    )

    g = torch.Generator()
    g.manual_seed(seed)  # urutan shuffle train bisa diulang persis

    # Generator terpisah untuk val, biar urutan shuffle train tidak ikut
    # bergeser saat val loader diiterasi.
    g_val = torch.Generator()
    g_val.manual_seed(seed)

    # Pengaturan loader disamakan dengan kode resmi (data_provider/data_factory.py):
    #   train & val : shuffle=True,  drop_last=True
    #   test        : shuffle=False, drop_last=True
    #  batch_sizenya 128, test dievaluasi pake 21 x 128 = 2688 sampel, sama
    # kayak angka di paper. Panjang dataset test tetap 2785.

    # utk train
    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        generator=g,
    )
    # utk val
    val_loader = DataLoader(
        datasets["val"],
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        generator=g_val,
    )
    # utk test
    test_loader = DataLoader(
        datasets["test"],
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader, scaler


# --------------------------------------------------------------------------- #
# Sanity check: python -m src.data
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    for use_tf in (False, True):
        tr, va, te, sc = get_dataloaders(use_time_features=use_tf)
        x, y = next(iter(tr))
        print(
            f"time_features={use_tf}: "
            f"train={len(tr.dataset)} val={len(va.dataset)} test={len(te.dataset)} | "
            f"x{tuple(x.shape)} y{tuple(y.shape)}"
        )
    # Angka resmi untuk L=336, T=96: train 8209, val 2785, test 2785
