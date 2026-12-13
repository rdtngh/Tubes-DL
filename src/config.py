"""Tahap 3: konfigurasi baseline dan eksperimen (seed, device, folder, hyperparameter).

Nilai baseline disamakan dengan skrip resmi PatchTST
(PatchTST_supervised/scripts/PatchTST/etth1.sh dan run_longExp.py), varian PatchTST/42:
L=336, P=16, S=8, 3 layer encoder, H=4, D=16, F=128, dropout 0.3, batch 128, lr 1e-4,
100 epoch, lradj "type3". Target paper (Tabel 3, ETTh1, T=96): MSE 0.375, MAE 0.399.

Pemakaian:
    from src.config import get_config
    cfg = get_config()                                 # baseline
    cfg = get_config(loss="huber", run_tag="huber")    # eksperimen B
    cfg = get_config(use_time_features=True, run_tag="timefeat")  # eksperimen A
"""
from __future__ import annotations

import copy

BASE_CONFIG = {
    # ---- umum ----
    "seed": 2021,                 # random_seed di skrip resmi
    "device": "auto",             # "auto" -> cuda bila ada, selain itu cpu
    "csv_path": "data/ETTh1.csv",
    "result_dir": "Results",          # sama dengan nama folder di repo
    "run_tag": "baseline",        # dipakai di nama file output, beda tiap eksperimen

    # ---- data ----
    "seq_len": 336,               # L, look-back
    "pred_len": 96,               # T, horizon
    "n_targets": 7,               # kanal yang diprediksi dan dievaluasi
    "use_time_features": False,   # eksperimen A: +4 kanal sin/cos jam & hari (data.py)
    "num_workers": 0,

    # ---- model (kontrak REQUIRED_KEYS di model.py) ----
    "enc_in": 7,                  # diisi otomatis: 7, atau 11 bila fitur waktu aktif
    "patch_len": 16,              # P
    "stride": 8,                  # S
    "padding_patch": "end",
    "e_layers": 3,
    "n_heads": 4,
    "d_model": 16,
    "d_ff": 128,
    "norm": "BatchNorm",
    "residual_attention": True,   # default res_attention=True di kode resmi
    "pos_embedding_init_range": 0.02,  # pe='zeros', learn_pe=True -> uniform(-0.02, 0.02)
    "dropout": 0.3,
    "attn_dropout": 0.0,
    "head_dropout": 0.0,
    "revin": True,
    "revin_eps": 1e-5,
    "revin_affine": False,

    # ---- training ----
    "batch_size": 128,
    "lr": 1e-4,
    "epochs": 100,
    "patience": 20,               # resmi 100 (praktis tanpa early stop); 20 agar hemat waktu Colab
    "lradj": "type3",             # lr tetap 2 epoch pertama, lalu x0.9 tiap epoch
    "loss": "mse",                # "mse" (baseline) atau "huber" (eksperimen B)
    "huber_delta": 1.0,           # data distandardisasi -> 1.0 = 1 standar deviasi
}


def get_config(**overrides) -> dict:
    """Salin BASE_CONFIG lalu timpa dengan argumen. Kunci yang tidak dikenal ditolak."""
    cfg = copy.deepcopy(BASE_CONFIG)
    unknown = [k for k in overrides if k not in cfg]
    if unknown:
        raise KeyError(f"Kunci config tidak dikenal: {unknown}")
    cfg.update(overrides)
    # Fitur waktu ditambahkan sebagai kanal input oleh data.py, jadi model cukup
    # menerima kanal lebih banyak. Prediksi dan loss tetap pada 7 kanal pertama.
    cfg["enc_in"] = cfg["n_targets"] + (4 if cfg["use_time_features"] else 0)
    if cfg["loss"] not in ("mse", "huber"):
        raise ValueError("loss hanya boleh 'mse' atau 'huber'")
    return cfg


def model_config(cfg: dict) -> dict:
    """Config untuk PatchTST(cfg). use_time_features selalu False di sisi model,
    karena fitur waktu sudah menjadi kanal input biasa (enc_in = 11)."""
    m = dict(cfg)
    m["use_time_features"] = False
    return m
