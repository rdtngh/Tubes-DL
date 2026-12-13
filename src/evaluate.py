"""Evaluasi test dan perbandingan hasil ETTh1 dengan Tabel 3 PatchTST/42."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import BASE_CONFIG, get_config, model_config
from src.data import DEFAULT_CSV, EXPECTED_COLUMNS, get_dataloaders
from src.model import PatchTST
from src.train import evaluate, make_loss
from src.utils import get_device


# Nie et al., ICLR 2023, Tabel 3, kolom PatchTST/42 (look-back 336).
PAPER_TARGETS = {
    96: (0.375, 0.399),
    192: (0.414, 0.421),
    336: (0.431, 0.436),
    720: (0.449, 0.466),
}
RUNS = ("baseline", "timefeat", "huber")


def evaluate_checkpoint(cfg: dict, checkpoint_path: Path | str) -> dict:
    """Ukur MSE dan MAE terstandardisasi pada 7 kanal target dari checkpoint terbaik."""
    device = get_device(cfg["device"])
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = PatchTST(model_config(cfg))
    model.load_state_dict(state)
    model.to(device)

    _, _, test_loader, _ = get_dataloaders(
        csv_path=cfg["csv_path"], seq_len=cfg["seq_len"], pred_len=cfg["pred_len"],
        batch_size=cfg["batch_size"], use_time_features=cfg["use_time_features"],
        num_workers=cfg["num_workers"], seed=cfg["seed"],
    )
    if len(test_loader) == 0:
        raise ValueError("Batch size melebihi jumlah window test dengan drop_last=True.")
    test = evaluate(model, test_loader, make_loss(cfg), device, cfg["n_targets"])
    return {
        "test_mse": test["mse"],
        "test_mae": test["mae"],
        "n_test_samples": len(test_loader) * test_loader.batch_size,
    }


def compare_runs(
    result_dir: Path | str = BASE_CONFIG["result_dir"],
    csv_path: Path | str = DEFAULT_CSV,
    device: str = "auto",
    source: str = "auto",
) -> pd.DataFrame:
    """Bandingkan baseline, A, dan B berdasarkan checkpoint atau ringkasan training.

    Mode auto memakai checkpoint jika tersedia. Mode summary memakai metrik
    tersimpan dan dapat dijalankan dengan berkas yang dilacak Git saja.
    """
    if source not in ("auto", "checkpoint", "summary"):
        raise ValueError("source harus 'auto', 'checkpoint', atau 'summary'.")

    result_dir = Path(result_dir)
    summaries = {}
    for run in RUNS:
        with (result_dir / f"summary_{run}.json").open(encoding="utf-8") as file:
            summaries[run] = json.load(file)

    baseline = summaries["baseline"]
    protocol = ("dataset", "seq_len", "pred_len", "batch_size", "n_test_samples")
    rows = []
    for run, summary in summaries.items():
        if summary["run_tag"] != run or summary["dataset"] != "ETTh1":
            raise ValueError(f"Identitas run ETTh1 tidak cocok pada summary_{run}.json.")
        if any(summary[key] != baseline[key] for key in protocol):
            raise ValueError(f"Protokol test {run} berbeda dari baseline.")

        checkpoint = result_dir / f"ckpt_ETTh1_T{summary['pred_len']}_{run}.pt"
        if source == "checkpoint" or (source == "auto" and checkpoint.is_file()):
            overrides = {key: summary[key] for key in BASE_CONFIG if key in summary}
            overrides.update(csv_path=csv_path, device=device)
            scores = evaluate_checkpoint(get_config(**overrides), checkpoint)
            if scores["n_test_samples"] != summary["n_test_samples"]:
                raise ValueError(f"Jumlah window test {run} berbeda dari ringkasan training.")
            score_source = "checkpoint"
        else:
            scores = {key: summary[key] for key in ("test_mse", "test_mae", "n_test_samples")}
            score_source = "summary"

        rows.append({
            "run": run,
            "seq_len": summary["seq_len"],
            "pred_len": summary["pred_len"],
            "best_epoch": summary["best_epoch"],
            "best_val_mse": summary["best_val_mse"],
            "score_source": score_source,
            **scores,
        })

    results = pd.DataFrame(rows)
    paper = PAPER_TARGETS.get(baseline["pred_len"]) if baseline["seq_len"] == 336 else None
    for index, metric in enumerate(("mse", "mae")):
        results[f"paper_{metric}"] = paper[index] if paper else float("nan")
        results[f"delta_{metric}_baseline"] = results[f"test_{metric}"] - results.loc[0, f"test_{metric}"]
        results[f"delta_{metric}_paper"] = results[f"test_{metric}"] - results[f"paper_{metric}"]
    return results


def compare_channels(
    result_dir: Path | str = BASE_CONFIG["result_dir"],
    pred_len: int = BASE_CONFIG["pred_len"],
) -> pd.DataFrame:
    """Bandingkan MSE dan MAE per kanal dari arsip prediksi eksperimen A dan B."""
    result_dir = Path(result_dir)
    channels = EXPECTED_COLUMNS[1:]
    results = pd.DataFrame({"channel": channels, "pred_len": pred_len})
    reference = None

    for run in ("timefeat", "huber"):
        path = result_dir / f"preds_ETTh1_T{pred_len}_{run}.npz"
        with np.load(path) as archive:
            pred, true = archive["pred"], archive["true"]

        if (
            true.ndim != 3
            or true.shape[0] == 0
            or true.shape[1:] != (pred_len, len(channels))
            or pred.shape != true.shape
        ):
            raise ValueError(f"Bentuk prediksi atau target tidak sesuai pada {path.name}.")
        if reference is None:
            reference = true
            results["n_test_samples"] = true.shape[0]
        elif not np.array_equal(true, reference):
            raise ValueError("Target test eksperimen A dan B harus identik.")

        error = pred - true
        if not np.isfinite(error).all():
            raise ValueError(f"Galat tidak hingga pada {path.name}.")
        results[f"mse_{run}"] = np.square(error, dtype=np.float64).mean(axis=(0, 1))
        results[f"mae_{run}"] = np.abs(error).mean(axis=(0, 1), dtype=np.float64)

    for metric in ("mse", "mae"):
        results[f"delta_{metric}_huber_vs_timefeat"] = (
            results[f"{metric}_huber"] - results[f"{metric}_timefeat"]
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=BASE_CONFIG["result_dir"])
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--device", default="auto", help="auto, cpu, atau cuda")
    parser.add_argument("--source", choices=("auto", "checkpoint", "summary"), default="auto")
    parser.add_argument("--per-channel", action="store_true", help="Bandingkan arsip A dan B per kanal")
    args = parser.parse_args()

    if args.per_channel:
        results = compare_channels(args.result_dir)
        output = args.result_dir / "metrics_per_channel.csv"
    else:
        results = compare_runs(args.result_dir, args.csv_path, args.device, args.source)
        output = args.result_dir / "comparison_ETTh1.csv"
    results.to_csv(output, index=False, float_format="%.8f")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Tabel disimpan di {output}")


if __name__ == "__main__":
    main()
