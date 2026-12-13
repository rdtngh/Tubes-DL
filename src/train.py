"""Tahap 3: training baseline (MSE) + pilihan Huber loss (eksperimen B).

Alur:
    1. config + seed + device
    2. DataLoader dari src/data.py (Anggota 1)
    3. PatchTST dari src/model.py (Anggota 2)
    4. tiap epoch: latih -> evaluasi val -> simpan checkpoint bila val MSE membaik
    5. muat checkpoint terbaik -> evaluasi test -> simpan log, ringkasan, prediksi

Checkpoint dipilih dengan val MSE (metrik pelaporan), bukan loss training, sehingga
baseline MSE dan eksperimen Huber dipilih dengan ukuran yang sama dan test tidak disentuh.

Contoh:
    python -m src.train                                   # baseline
    python -m src.train --exp A                           # eksperimen A (fitur waktu)
    python -m src.train --exp B                           # eksperimen B (Huber loss)
    python -m src.train --loss huber --run_tag huber      # eksperimen B (manual)
    python -m src.train --time_features --run_tag timefeat  # eksperimen A (manual)
    python -m src.train --patch_len 24 --stride 12 --run_tag p24s12
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import get_config, get_experiment_config, model_config
from src.data import get_dataloaders
from src.model import PatchTST
from src.utils import (adjust_learning_rate, count_params, ensure_dir, get_device,
                       mae, mse, save_json, set_seed)


def make_loss(cfg: dict) -> nn.Module:
    if cfg["loss"] == "mse":
        return nn.MSELoss()
    return nn.HuberLoss(delta=cfg["huber_delta"])


def forward_targets(model, x, n_targets):
    """Prediksi hanya kanal target (7). Kanal fitur waktu, bila ada, dibuang."""
    return model(x)[:, :, :n_targets]


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, n_targets, return_arrays=False):
    model.eval()
    preds, trues, losses = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        p = forward_targets(model, x, n_targets)
        losses.append(loss_fn(p, y).item())
        preds.append(p.cpu().numpy())
        trues.append(y.cpu().numpy())
    pred, true = np.concatenate(preds), np.concatenate(trues)
    out = {"loss": float(np.mean(losses)), "mse": mse(pred, true), "mae": mae(pred, true)}
    if return_arrays:
        out["pred"], out["true"] = pred, true
    return out


def train(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    out_dir = ensure_dir(cfg["result_dir"])
    name = f"ETTh1_T{cfg['pred_len']}_{cfg['run_tag']}"
    ckpt_path = out_dir / f"ckpt_{name}.pt"

    train_loader, val_loader, test_loader, _ = get_dataloaders(
        csv_path=cfg["csv_path"], seq_len=cfg["seq_len"], pred_len=cfg["pred_len"],
        batch_size=cfg["batch_size"], use_time_features=cfg["use_time_features"],
        num_workers=cfg["num_workers"], seed=cfg["seed"],
    )

    model = PatchTST(model_config(cfg)).to(device)
    loss_fn = make_loss(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n_t = cfg["n_targets"]
    print(f"[train] device={device} run={cfg['run_tag']} loss={cfg['loss']} "
          f"params={count_params(model)} enc_in={cfg['enc_in']}")

    best_val, best_epoch, bad, log = float("inf"), -1, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        lr = adjust_learning_rate(optimizer, epoch, cfg["lr"], cfg["lradj"])
        model.train()
        t0, run_loss = time.time(), []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(forward_targets(model, x, n_t), y)
            loss.backward()
            optimizer.step()
            run_loss.append(loss.item())

        val = evaluate(model, val_loader, loss_fn, device, n_t)
        row = {"epoch": epoch, "lr": lr, "train_loss": round(float(np.mean(run_loss)), 6),
               "val_loss": round(val["loss"], 6), "val_mse": round(val["mse"], 6),
               "val_mae": round(val["mae"], 6), "detik": round(time.time() - t0, 1)}
        log.append(row)
        print(row)

        if val["mse"] < best_val:
            best_val, best_epoch, bad = val["mse"], epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"[train] early stopping pada epoch {epoch}")
                break

    pd.DataFrame(log).to_csv(out_dir / f"log_train_{cfg['run_tag']}.csv", index=False)

    # ---- test dengan checkpoint terbaik ----
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test = evaluate(model, test_loader, loss_fn, device, n_t, return_arrays=True)
    np.savez(out_dir / f"preds_{name}.npz", pred=test["pred"], true=test["true"])

    summary = {k: cfg[k] for k in ("seq_len", "pred_len", "enc_in", "loss", "huber_delta",
                                    "lr", "batch_size", "seed", "use_time_features",
                                    "patch_len", "stride", "run_tag")}
    summary.update({"dataset": "ETTh1", "model": "PatchTST", "best_epoch": best_epoch,
                    "best_val_mse": best_val, "test_mse": test["mse"], "test_mae": test["mae"],
                    "n_test_samples": int(test["pred"].shape[0]),
                    "paper_mse": 0.375, "paper_mae": 0.399,
                    "train_time_s": round(sum(r["detik"] for r in log), 1)})
    save_json(summary, out_dir / f"summary_{cfg['run_tag']}.json")
    print(f"[train] epoch terbaik {best_epoch} | TEST MSE {test['mse']:.4f} MAE {test['mae']:.4f} "
          f"(paper 0.375 / 0.399)")
    return summary


def parse_args() -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["A", "B", "a", "b"], help="Jalankan preset eksperimen A atau B")
    p.add_argument("--loss", choices=["mse", "huber"])
    p.add_argument("--huber_delta", type=float)
    p.add_argument("--time_features", action="store_true")
    p.add_argument("--patch_len", type=int)
    p.add_argument("--stride", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--run_tag", type=str)
    p.add_argument("--csv_path", type=str)
    p.add_argument("--result_dir", type=str)
    a = vars(p.parse_args())
    exp = a.pop("exp")
    over = {k: v for k, v in a.items() if v is not None and k != "time_features"}
    if a["time_features"]:
        over["use_time_features"] = True
    return get_experiment_config(exp, **over) if exp else get_config(**over)


if __name__ == "__main__":
    train(parse_args())
