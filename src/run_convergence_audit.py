from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from kgdata import load_kg
from models import build_model
from engine import (
    device_from_arg,
    train_model,
    save_json,
    set_seed,
)


MODELS = [
    "ComplEx",
    "RotatE",
    "CompGCN",
    "TuckER",
]


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--data",
        default="data/seed_701",
    )
    ap.add_argument(
        "--config",
        default="config/selected_configs.json",
    )
    ap.add_argument(
        "--out",
        default="results/convergence_audit",
    )
    ap.add_argument(
        "--device",
        default="auto",
    )
    ap.add_argument(
        "--training-seed",
        type=int,
        default=31027,
    )
    ap.add_argument(
        "--max-epochs",
        type=int,
        default=1000,
    )

    args = ap.parse_args()

    device = device_from_arg(args.device)
    data = load_kg(Path(args.data))

    selected = load_json(args.config)

    out_root = Path(args.out)
    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "============================================================"
    )
    print("BASELINE CONVERGENCE AUDIT")
    print(
        "============================================================"
    )
    print("device:", device)
    print("development graph: seed_701")
    print(
        "training seed:",
        args.training_seed,
    )
    print(
        "maximum epochs:",
        args.max_epochs,
    )
    print(
        "TEST SPLIT IS NOT USED FOR THIS AUDIT"
    )
    print()

    summary = []

    for name in MODELS:

        print(
            "\n============================================================"
        )
        print("MODEL:", name)
        print(
            "============================================================"
        )

        entry = selected["models"][name]

        cfg = dict(
            entry["best_config"]
        )

        original_val = float(
            entry["hpo_validation_mrr"]
        )

        original_max_epochs = int(
            cfg.get(
                "max_epochs",
                500,
            )
        )

        print(
            "original HPO validation MRR:",
            f"{original_val:.6f}",
        )
        print(
            "original max epochs:",
            original_max_epochs,
        )
        print(
            "audit max epochs:",
            args.max_epochs,
        )

        set_seed(
            args.training_seed
        )

        model = build_model(
            name,
            data.num_entities,
            data.num_relations,
            cfg,
        ).to(device)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(
                device
            )

        start = time.perf_counter()

        training = train_model(
            model,
            data,
            cfg,
            args.training_seed,
            max_epochs_override=args.max_epochs,
        )

        elapsed = (
            time.perf_counter()
            - start
        )

        best_val = float(
            training["best_val_mrr"]
        )

        best_epoch = int(
            training["best_epoch"]
        )

        delta = (
            best_val
            - original_val
        )

        post_500 = (
            best_epoch > 500
        )

        peak_gpu = (
            float(
                torch.cuda.max_memory_allocated(
                    device
                )
                / 1024**3
            )
            if device.type == "cuda"
            else 0.0
        )

        model_out = (
            out_root / name
        )
        model_out.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_json(
            model_out
            / "training_history.json",
            training["history"],
        )

        save_json(
            model_out
            / "audit_result.json",
            {
                "model": name,
                "training_seed":
                    args.training_seed,
                "original_hpo_val_mrr":
                    original_val,
                "original_max_epochs":
                    original_max_epochs,
                "audit_max_epochs":
                    args.max_epochs,
                "audit_best_val_mrr":
                    best_val,
                "audit_best_epoch":
                    best_epoch,
                "delta_val_mrr":
                    delta,
                "best_epoch_after_500":
                    post_500,
                "training_seconds":
                    elapsed,
                "peak_gpu_gb":
                    peak_gpu,
                "test_evaluated":
                    False,
            },
        )

        summary.append(
            {
                "model": name,
                "original_hpo_val_mrr":
                    original_val,
                "audit_best_val_mrr":
                    best_val,
                "delta_val_mrr":
                    delta,
                "original_max_epochs":
                    original_max_epochs,
                "audit_best_epoch":
                    best_epoch,
                "best_epoch_after_500":
                    post_500,
                "training_seconds":
                    elapsed,
                "peak_gpu_gb":
                    peak_gpu,
            }
        )

        print(
            f"best validation MRR = "
            f"{best_val:.6f}"
        )
        print(
            f"best epoch = "
            f"{best_epoch}"
        )
        print(
            f"delta vs HPO = "
            f"{delta:+.6f}"
        )
        print(
            "best epoch after 500:",
            post_500,
        )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    csv_path = (
        out_root / "summary.csv"
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                summary[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(summary)

    save_json(
        out_root / "protocol.json",
        {
            "models": MODELS,
            "development_seed": 701,
            "training_seed":
                args.training_seed,
            "audit_max_epochs":
                args.max_epochs,
            "selection_metric":
                "validation_filtered_MRR",
            "test_evaluated":
                False,
            "purpose":
                "convergence audit only",
        },
    )

    print()
    print(
        "============================================================"
    )
    print(
        "CONVERGENCE AUDIT COMPLETED"
    )
    print(
        "============================================================"
    )
    print(
        "Summary:",
        csv_path,
    )


if __name__ == "__main__":
    main()
