"""Tahap 3: utilitas training (seed, device, folder, penjadwal lr, metrik, simpan hasil)."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Setel semua sumber acak agar hasil bisa diulang."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def adjust_learning_rate(optimizer, epoch: int, base_lr: float, lradj: str = "type3") -> float:
    """Sama dengan utils/tools.py kode resmi. epoch dihitung dari 1."""
    if lradj == "type3":
        lr = base_lr if epoch < 3 else base_lr * (0.9 ** (epoch - 3))
    elif lradj == "type1":
        lr = base_lr * (0.5 ** (epoch - 1))
    elif lradj == "constant":
        lr = base_lr
    else:
        raise ValueError(f"lradj tidak dikenal: {lradj}")
    for g in optimizer.param_groups:
        g["lr"] = lr
    return lr


def mse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean((pred - true) ** 2))


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - true)))


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_json(obj: dict, path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
