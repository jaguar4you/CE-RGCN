from __future__ import annotations

import argparse
import ast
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
    save_checkpoint,
    set_seed,
)


VARIANTS = ["CE-RGCN", "CE-RGCN-B"]

CONFIG_KEYS = {
    "dim",
    "lr",
    "weight_decay",
    "dropout",
    "objective",
    "batch_size",
    "max_epochs",
    "eval_every",
    "patience",
    "eval_batch_size",
    "label_smoothing",
    "layers",
    "bases",
}


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def convert_value(v):
    if v is None:
        return None

    if not isinstance(v, str):
        return v

    s = v.strip()

    if s == "":
        return None

    try:
        return ast.literal_eval(s)
    except Exception:
        return s


def load_previous_trial_configs(root):
    root = Path(root)

    configs = []

    # First try per-trial config files.
    for d in sorted(root.glob("trial_*")):
        for name in (
            "config.json",
            "trial_config.json",
        ):
            p = d / name

            if p.exists():
                configs.append(
                    load_json(p)
                )
                break

    if len(configs) >= 20:
        return configs[:20]

    # Fallback: trials.csv
    csv_path = root / "trials.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"No trial configurations found: {root}"
        )

    configs = []

    with csv_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            if "config" in row and row["config"]:
                raw = row["config"]

                try:
                    cfg = json.loads(raw)
                except Exception:
                    cfg = ast.literal_eval(raw)

                configs.append(cfg)
                continue

            cfg = {}

            for key in CONFIG_KEYS:
                if key in row:
                    value = convert_value(
                        row[key]
                    )

                    if value is not None:
                        cfg[key] = value

            configs.append(cfg)

    if len(configs) < 20:
        raise RuntimeError(
            f"Expected 20 trials in {root}, "
            f"but found {len(configs)}"
        )

    return configs[:20]


def parameter_count(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def write_trials_csv(path, rows):
    if not rows:
        return

    keys = list(rows[0].keys())

    with Path(path).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=keys,
        )

        writer.writeheader()
        writer.writerows(rows)


def train_converged_complex(
    data,
    cfg,
    training_seed,
    device,
    out_dir,
):
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cfg = dict(cfg)

    # Convergence audit showed that 500 epochs
    # truncated ComplEx before its optimum.
    cfg["max_epochs"] = 1000

    set_seed(training_seed)

    model = build_model(
        "ComplEx",
        data.num_entities,
        data.num_relations,
        cfg,
    ).to(device)

    print()
    print("=" * 60)
    print("CONVERGED ComplEx")
    print("=" * 60)

    start = time.perf_counter()

    training = train_model(
        model,
        data,
        cfg,
        training_seed,
        max_epochs_override=1000,
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    print(
        "ComplEx best validation MRR:",
        f"{training['best_val_mrr']:.6f}",
    )

    print(
        "ComplEx best epoch:",
        training["best_epoch"],
    )

    save_json(
        out_dir / "config.json",
        cfg,
    )

    save_json(
        out_dir / "training_history.json",
        training["history"],
    )

    save_json(
        out_dir / "summary.json",
        {
            "model": "ComplEx",
            "best_val_mrr":
                training["best_val_mrr"],
            "best_epoch":
                training["best_epoch"],
            "training_seconds":
                elapsed,
            "parameters":
                parameter_count(model),
            "training_seed":
                training_seed,
            "max_epochs":
                1000,
        },
    )

    save_checkpoint(
        out_dir / "checkpoint.pt",
        model,
        cfg,
        {
            "best_val_mrr":
                training["best_val_mrr"],
            "best_epoch":
                training["best_epoch"],
        },
    )

    return model, cfg, training


def run_variant_hpo(
    name,
    data,
    trial_configs,
    complex_model,
    complex_export,
    training_seed,
    device,
    out_dir,
):
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    best_mrr = -1.0
    best_trial = None
    best_cfg = None
    best_epoch = None
    best_identity = None

    for idx, source_cfg in enumerate(
        trial_configs,
        start=1,
    ):
        cfg = dict(source_cfg)

        # Exact ComplEx warm-start requires
        # the same embedding dimension.
        cfg["dim"] = 128

        # Avoid another convergence ceiling.
        cfg["max_epochs"] = 1000

        trial_dir = (
            out_dir
            / f"trial_{idx:02d}"
        )

        trial_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        set_seed(training_seed)

        model = build_model(
            name,
            data.num_entities,
            data.num_relations,
            cfg,
            pretrained=complex_export,
        ).to(device)

        identity_error = (
            model.identity_error(
                data,
                complex_model,
                1024,
            )
        )

        if identity_error >= 1e-6:
            raise RuntimeError(
                f"{name} trial {idx}: "
                f"identity error = "
                f"{identity_error:.6e}"
            )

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
            training_seed,
            max_epochs_override=1000,
        )

        elapsed = (
            time.perf_counter()
            - start
        )

        val_mrr = float(
            training["best_val_mrr"]
        )

        epoch = int(
            training["best_epoch"]
        )

        params = parameter_count(model)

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

        print(
            f"[{name}] "
            f"trial {idx:02d}/20 "
            f"val_MRR={val_mrr:.6f} "
            f"epoch={epoch} "
            f"identity={identity_error:.3e}"
        )

        save_json(
            trial_dir / "config.json",
            cfg,
        )

        save_json(
            trial_dir
            / "training_history.json",
            training["history"],
        )

        save_json(
            trial_dir / "summary.json",
            {
                "trial": idx,
                "model": name,
                "val_mrr": val_mrr,
                "best_epoch": epoch,
                "identity_error":
                    identity_error,
                "parameters": params,
                "training_seconds":
                    elapsed,
                "peak_gpu_gb":
                    peak_gpu,
            },
        )

        row = {
            "trial": idx,
            "val_mrr": val_mrr,
            "best_epoch": epoch,
            "identity_error":
                identity_error,
            "parameters": params,
            "training_seconds":
                elapsed,
            "peak_gpu_gb":
                peak_gpu,
            "config":
                json.dumps(
                    cfg,
                    sort_keys=True,
                ),
        }

        rows.append(row)

        if val_mrr > best_mrr:
            best_mrr = val_mrr
            best_trial = idx
            best_cfg = dict(cfg)
            best_epoch = epoch
            best_identity = (
                identity_error
            )

            save_checkpoint(
                out_dir
                / "best_checkpoint.pt",
                model,
                cfg,
                {
                    "trial":
                        best_trial,
                    "best_val_mrr":
                        best_mrr,
                    "best_epoch":
                        best_epoch,
                    "identity_error":
                        best_identity,
                },
            )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_trials_csv(
        out_dir / "trials.csv",
        rows,
    )

    save_json(
        out_dir / "best_config.json",
        best_cfg,
    )

    save_json(
        out_dir / "best_summary.json",
        {
            "model": name,
            "trial": best_trial,
            "val_mrr": best_mrr,
            "best_epoch": best_epoch,
            "identity_error":
                best_identity,
            "training_seed":
                training_seed,
            "max_epochs": 1000,
        },
    )

    return {
        "model": name,
        "trial": best_trial,
        "val_mrr": best_mrr,
        "best_epoch": best_epoch,
        "identity_error":
            best_identity,
    }


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--data",
        default=(
            ""
            "data/seed_701"
        ),
    )

    ap.add_argument(
        "--selected-configs",
        default=(
            "config/"
            "selected_configs.json"
        ),
    )

    ap.add_argument(
        "--old-hpo-root",
        default="results/hpo",
    )

    ap.add_argument(
        "--out",
        default=(
            "results/"
            "hpo_converged"
        ),
    )

    ap.add_argument(
        "--training-seed",
        type=int,
        default=31027,
    )

    ap.add_argument(
        "--device",
        default="auto",
    )

    args = ap.parse_args()

    device = device_from_arg(
        args.device
    )

    data = load_kg(
        Path(args.data)
    )

    selected = load_json(
        args.selected_configs
    )

    complex_cfg = dict(
        selected["models"]
        ["ComplEx"]
        ["best_config"]
    )

    if int(
        complex_cfg["dim"]
    ) != 128:
        raise RuntimeError(
            "Expected selected ComplEx "
            "dimension = 128."
        )

    out_root = Path(
        args.out
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print(
        "CONVERGED ComplEx + "
        "CE-RGCN RE-HPO"
    )
    print("=" * 60)
    print("device:", device)
    print("development seed: 701")
    print(
        "training seed:",
        args.training_seed,
    )
    print(
        "test split is not used "
        "for model selection"
    )

    complex_model, _, complex_training = (
        train_converged_complex(
            data,
            complex_cfg,
            args.training_seed,
            device,
            out_root / "ComplEx",
        )
    )

    complex_model.eval()

    complex_export = {
        k: v.detach().cpu()
        for k, v
        in complex_model
        .export_complex()
        .items()
    }

    final = []

    for name in VARIANTS:

        old_dir = (
            Path(args.old_hpo_root)
            / name
        )

        trial_configs = (
            load_previous_trial_configs(
                old_dir
            )
        )

        print()
        print("=" * 60)
        print(
            f"{name}: "
            "re-evaluating the same "
            "20 HPO configurations"
        )
        print("=" * 60)

        result = run_variant_hpo(
            name,
            data,
            trial_configs,
            complex_model,
            complex_export,
            args.training_seed,
            device,
            out_root / name,
        )

        final.append(result)

    comparison = [
        {
            "model": "ComplEx",
            "best_val_mrr":
                complex_training[
                    "best_val_mrr"
                ],
            "best_epoch":
                complex_training[
                    "best_epoch"
                ],
            "trial":
                "fixed",
            "identity_error":
                "",
        }
    ]

    for r in final:
        comparison.append(
            {
                "model":
                    r["model"],
                "best_val_mrr":
                    r["val_mrr"],
                "best_epoch":
                    r["best_epoch"],
                "trial":
                    r["trial"],
                "identity_error":
                    r["identity_error"],
            }
        )

    with (
        out_root
        / "comparison.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "best_val_mrr",
                "best_epoch",
                "trial",
                "identity_error",
            ],
        )

        writer.writeheader()
        writer.writerows(
            comparison
        )

    print()
    print("=" * 60)
    print(
        "CONVERGED CE HPO COMPLETED"
    )
    print("=" * 60)
    print(
        "Result:",
        out_root
        / "comparison.csv"
    )


if __name__ == "__main__":
    main()
