from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

import engine
from kgdata import load_kg
from models import build_model


BENCHMARK_SEED = 211
TRAINING_SEED = 17
MODEL_NAME = "CE-RGCN-B"

GPU_REPEATS = 10
CPU_REPEATS = 3


# ============================================================
# I/O
# ============================================================

def load_json(path):
    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def save_json(path, obj):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            obj,
            indent=2,
        ),
        encoding="utf-8",
    )


def write_csv(path, rows):
    if not rows:
        return

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = []
    seen = set()

    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            restval="",
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Metric helpers
# ============================================================

def evaluate_once(
    model,
    data,
    batch_size,
):
    model.eval()

    plain = engine.evaluate(
        model,
        data,
        split="test",
        type_constrained=False,
        per_family=True,
        batch_size=batch_size,
    )

    typed = engine.evaluate(
        model,
        data,
        split="test",
        type_constrained=True,
        per_family=True,
        batch_size=batch_size,
    )

    return {
        "MRR":
            float(
                plain["MRR"]
            ),

        "Hits@1":
            float(
                plain["Hits@1"]
            ),

        "Hits@3":
            float(
                plain["Hits@3"]
            ),

        "Hits@10":
            float(
                plain["Hits@10"]
            ),

        "MeanRank":
            float(
                plain["MeanRank"]
            ),

        "type_MRR":
            float(
                typed["MRR"]
            ),

        "type_Hits@1":
            float(
                typed["Hits@1"]
            ),

        "type_Hits@3":
            float(
                typed["Hits@3"]
            ),

        "type_Hits@10":
            float(
                typed["Hits@10"]
            ),

        "type_MeanRank":
            float(
                typed["MeanRank"]
            ),
    }


def max_abs_tensor_diff(
    a,
    b,
):
    return float(
        torch.max(
            torch.abs(
                a.detach()
                .cpu()
                .float()
                - b.detach()
                .cpu()
                .float()
            )
        ).item()
    )


def metric_difference(
    a,
    b,
):
    return {
        key: (
            float(a[key])
            - float(b[key])
        )
        for key in a.keys()
        if key in b
        and isinstance(
            a[key],
            (
                int,
                float,
            ),
        )
        and isinstance(
            b[key],
            (
                int,
                float,
            ),
        )
    }


# ============================================================
# Model loading
# ============================================================

def load_model(
    checkpoint,
    data,
    device,
):
    config = dict(
        checkpoint[
            "config"
        ]
    )

    model = build_model(
        MODEL_NAME,
        data.num_entities,
        data.num_relations,
        config,
    ).to(
        device
    )

    model.load_state_dict(
        checkpoint[
            "state_dict"
        ]
    )

    model.eval()

    return (
        model,
        config,
    )


# ============================================================
# Repeated encoding test
# ============================================================

def repeated_encode_test(
    model,
    data,
    repeats,
):
    rows = []

    reference = None

    model.eval()

    with torch.no_grad():

        for repeat in range(
            repeats
        ):

            z = (
                model.encode(
                    data
                )
                .detach()
                .cpu()
            )

            if reference is None:

                reference = (
                    z.clone()
                )

                diff = 0.0

            else:

                diff = (
                    max_abs_tensor_diff(
                        z,
                        reference,
                    )
                )

            rows.append(
                {
                    "repeat":
                        repeat + 1,

                    "max_abs_diff_from_repeat_1":
                        diff,

                    "embedding_norm":
                        float(
                            torch.linalg.vector_norm(
                                z.float()
                            ).item()
                        ),

                    "finite":
                        bool(
                            torch.isfinite(
                                z
                            ).all().item()
                        ),
                }
            )

    return rows


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        default=(
            "data"
        ),
    )

    parser.add_argument(
        "--checkpoint-root",
        default=(
            "results/main_converged"
        ),
    )

    parser.add_argument(
        "--out",
        default=(
            "results/topology_evaluation/"
            "reproduction_diagnostic"
        ),
    )

    args = parser.parse_args()

    out_root = Path(
        args.out
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = load_kg(
        Path(
            args.data_root
        )
        / f"seed_{BENCHMARK_SEED}"
    )

    model_root = (
        Path(
            args.checkpoint_root
        )
        / f"benchmark_{BENCHMARK_SEED}"
        / f"train_{TRAINING_SEED}"
        / MODEL_NAME
    )

    checkpoint_path = (
        model_root
        / "checkpoint.pt"
    )

    metrics_path = (
        model_root
        / "metrics.json"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            checkpoint_path
        )

    if not metrics_path.exists():
        raise FileNotFoundError(
            metrics_path
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if (
        "state_dict"
        not in checkpoint
        or "config"
        not in checkpoint
    ):

        raise RuntimeError(
            "Checkpoint does not contain "
            "state_dict and config."
        )

    metrics_file = load_json(
        metrics_path
    )

    config = dict(
        checkpoint[
            "config"
        ]
    )

    batch_size = int(
        config.get(
            "eval_batch_size",
            32,
        )
    )

    print("=" * 76)
    print(
        "ORIGINAL TOPOLOGY REPRODUCTION DIAGNOSTIC"
    )
    print("=" * 76)

    print(
        "benchmark:",
        BENCHMARK_SEED,
    )

    print(
        "training seed:",
        TRAINING_SEED,
    )

    print(
        "model:",
        MODEL_NAME,
    )

    print(
        "eval batch size:",
        batch_size,
    )

    print(
        "PyTorch:",
        torch.__version__,
    )

    print(
        "CUDA available:",
        torch.cuda.is_available(),
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            ),
        )

    print()

    # ========================================================
    # 1. Check metrics.json vs checkpoint extra metrics
    # ========================================================

    print("=" * 76)
    print(
        "CHECK 1 - STORED METRIC CONSISTENCY"
    )
    print("=" * 76)

    stored_plain = {
        key:
            float(
                metrics_file[
                    "unconstrained"
                ][key]
            )
        for key in [
            "MRR",
            "Hits@1",
            "Hits@3",
            "Hits@10",
            "MeanRank",
        ]
    }

    stored_plain[
        "type_MRR"
    ] = float(
        metrics_file[
            "type_constrained"
        ][
            "MRR"
        ]
    )

    stored_plain[
        "type_Hits@1"
    ] = float(
        metrics_file[
            "type_constrained"
        ][
            "Hits@1"
        ]
    )

    stored_plain[
        "type_Hits@3"
    ] = float(
        metrics_file[
            "type_constrained"
        ][
            "Hits@3"
        ]
    )

    stored_plain[
        "type_Hits@10"
    ] = float(
        metrics_file[
            "type_constrained"
        ][
            "Hits@10"
        ]
    )

    stored_plain[
        "type_MeanRank"
    ] = float(
        metrics_file[
            "type_constrained"
        ][
            "MeanRank"
        ]
    )

    print(
        "metrics.json MRR:",
        f"{stored_plain['MRR']:.12f}",
    )

    print(
        "metrics.json type-MRR:",
        f"{stored_plain['type_MRR']:.12f}",
    )

    checkpoint_extra_metrics = None

    extra = checkpoint.get(
        "extra",
        {},
    )

    if (
        isinstance(
            extra,
            dict,
        )
        and isinstance(
            extra.get(
                "metrics"
            ),
            dict,
        )
    ):

        checkpoint_extra_metrics = (
            extra[
                "metrics"
            ]
        )

        ckpt_mrr = float(
            checkpoint_extra_metrics[
                "unconstrained"
            ][
                "MRR"
            ]
        )

        ckpt_type_mrr = float(
            checkpoint_extra_metrics[
                "type_constrained"
            ][
                "MRR"
            ]
        )

        print(
            "checkpoint extra MRR:",
            f"{ckpt_mrr:.12f}",
        )

        print(
            "checkpoint extra type-MRR:",
            f"{ckpt_type_mrr:.12f}",
        )

        print(
            "metrics-file vs checkpoint "
            "MRR diff:",
            f"{abs(ckpt_mrr - stored_plain['MRR']):.12e}",
        )

        print(
            "metrics-file vs checkpoint "
            "type-MRR diff:",
            f"{abs(ckpt_type_mrr - stored_plain['type_MRR']):.12e}",
        )

    else:

        print(
            "Checkpoint does not contain "
            "extra.metrics."
        )

    # ========================================================
    # 2. GPU repeated encoding
    # ========================================================

    gpu_metric_rows = []
    gpu_encode_rows = []

    if torch.cuda.is_available():

        print()
        print("=" * 76)
        print(
            "CHECK 2 - GPU REPEATED ENCODING"
        )
        print("=" * 76)

        device = torch.device(
            "cuda"
        )

        (
            gpu_model,
            _,
        ) = load_model(
            checkpoint,
            data,
            device,
        )

        gpu_encode_rows = (
            repeated_encode_test(
                gpu_model,
                data,
                GPU_REPEATS,
            )
        )

        max_encode_diff = max(
            row[
                "max_abs_diff_from_repeat_1"
            ]
            for row in gpu_encode_rows
        )

        for row in (
            gpu_encode_rows
        ):

            print(
                f"encode repeat="
                f"{row['repeat']:02d} "
                f"max_diff="
                f"{row['max_abs_diff_from_repeat_1']:.12e}"
            )

        print(
            "GPU maximum repeated-encode diff:",
            f"{max_encode_diff:.12e}",
        )

        # ====================================================
        # 3. GPU repeated ranking evaluation
        # ====================================================

        print()
        print("=" * 76)
        print(
            "CHECK 3 - GPU REPEATED RANKING"
        )
        print("=" * 76)

        for repeat in range(
            GPU_REPEATS
        ):

            result = evaluate_once(
                gpu_model,
                data,
                batch_size,
            )

            row = {
                "repeat":
                    repeat + 1,

                **result,

                "MRR_minus_stored":
                    (
                        result[
                            "MRR"
                        ]
                        - stored_plain[
                            "MRR"
                        ]
                    ),

                "type_MRR_minus_stored":
                    (
                        result[
                            "type_MRR"
                        ]
                        - stored_plain[
                            "type_MRR"
                        ]
                    ),
            }

            gpu_metric_rows.append(
                row
            )

            print(
                f"GPU repeat="
                f"{repeat + 1:02d} "
                f"MRR="
                f"{result['MRR']:.12f} "
                f"delta="
                f"{row['MRR_minus_stored']:+.12e} "
                f"type-MRR="
                f"{result['type_MRR']:.12f} "
                f"type-delta="
                f"{row['type_MRR_minus_stored']:+.12e}"
            )

        del gpu_model

        torch.cuda.empty_cache()

    # ========================================================
    # 4. CPU repeated encoding / ranking
    # ========================================================

    print()
    print("=" * 76)
    print(
        "CHECK 4 - CPU REPEATED EVALUATION"
    )
    print("=" * 76)

    cpu_device = torch.device(
        "cpu"
    )

    (
        cpu_model,
        _,
    ) = load_model(
        checkpoint,
        data,
        cpu_device,
    )

    cpu_encode_rows = (
        repeated_encode_test(
            cpu_model,
            data,
            CPU_REPEATS,
        )
    )

    for row in cpu_encode_rows:

        print(
            f"CPU encode repeat="
            f"{row['repeat']:02d} "
            f"max_diff="
            f"{row['max_abs_diff_from_repeat_1']:.12e}"
        )

    cpu_metric_rows = []

    for repeat in range(
        CPU_REPEATS
    ):

        result = evaluate_once(
            cpu_model,
            data,
            batch_size,
        )

        row = {
            "repeat":
                repeat + 1,

            **result,

            "MRR_minus_stored":
                (
                    result[
                        "MRR"
                    ]
                    - stored_plain[
                        "MRR"
                    ]
                ),

            "type_MRR_minus_stored":
                (
                    result[
                        "type_MRR"
                    ]
                    - stored_plain[
                        "type_MRR"
                    ]
                ),
        }

        cpu_metric_rows.append(
            row
        )

        print(
            f"CPU repeat="
            f"{repeat + 1:02d} "
            f"MRR="
            f"{result['MRR']:.12f} "
            f"delta="
            f"{row['MRR_minus_stored']:+.12e} "
            f"type-MRR="
            f"{result['type_MRR']:.12f}"
        )

    # ========================================================
    # 5. Deterministic-algorithm probe on GPU
    # ========================================================

    deterministic_probe = {
        "attempted":
            False,

        "succeeded":
            False,

        "error":
            None,
    }

    if torch.cuda.is_available():

        print()
        print("=" * 76)
        print(
            "CHECK 5 - CUDA DETERMINISTIC-ALGORITHM PROBE"
        )
        print("=" * 76)

        deterministic_probe[
            "attempted"
        ] = True

        previous_state = (
            torch.are_deterministic_algorithms_enabled()
        )

        try:

            torch.use_deterministic_algorithms(
                True
            )

            (
                det_model,
                _,
            ) = load_model(
                checkpoint,
                data,
                torch.device(
                    "cuda"
                ),
            )

            det_result = evaluate_once(
                det_model,
                data,
                batch_size,
            )

            deterministic_probe[
                "succeeded"
            ] = True

            deterministic_probe[
                "MRR"
            ] = det_result[
                "MRR"
            ]

            deterministic_probe[
                "type_MRR"
            ] = det_result[
                "type_MRR"
            ]

            print(
                "Deterministic GPU evaluation succeeded."
            )

            print(
                "MRR:",
                f"{det_result['MRR']:.12f}",
            )

            print(
                "type-MRR:",
                f"{det_result['type_MRR']:.12f}",
            )

            del det_model

        except RuntimeError as exc:

            deterministic_probe[
                "error"
            ] = str(
                exc
            )

            print(
                "Deterministic GPU evaluation "
                "raised RuntimeError:"
            )

            print(
                str(exc)
            )

        finally:

            torch.use_deterministic_algorithms(
                previous_state
            )

            torch.cuda.empty_cache()

    # ========================================================
    # Save outputs
    # ========================================================

    write_csv(
        out_root
        / "gpu_encode_repeats.csv",
        gpu_encode_rows,
    )

    write_csv(
        out_root
        / "gpu_metric_repeats.csv",
        gpu_metric_rows,
    )

    write_csv(
        out_root
        / "cpu_encode_repeats.csv",
        cpu_encode_rows,
    )

    write_csv(
        out_root
        / "cpu_metric_repeats.csv",
        cpu_metric_rows,
    )

    summary = {
        "benchmark_seed":
            BENCHMARK_SEED,

        "training_seed":
            TRAINING_SEED,

        "model":
            MODEL_NAME,

        "config":
            config,

        "stored_metrics":
            stored_plain,

        "checkpoint_extra_metrics_present":
            checkpoint_extra_metrics
            is not None,

        "gpu_available":
            torch.cuda.is_available(),

        "gpu_repeats":
            GPU_REPEATS,

        "cpu_repeats":
            CPU_REPEATS,

        "gpu_max_encode_diff":
            (
                max(
                    row[
                        "max_abs_diff_from_repeat_1"
                    ]
                    for row in gpu_encode_rows
                )
                if gpu_encode_rows
                else None
            ),

        "gpu_unique_MRR_values":
            sorted(
                {
                    row[
                        "MRR"
                    ]
                    for row in gpu_metric_rows
                }
            ),

        "gpu_unique_type_MRR_values":
            sorted(
                {
                    row[
                        "type_MRR"
                    ]
                    for row in gpu_metric_rows
                }
            ),

        "cpu_max_encode_diff":
            max(
                row[
                    "max_abs_diff_from_repeat_1"
                ]
                for row in cpu_encode_rows
            ),

        "cpu_unique_MRR_values":
            sorted(
                {
                    row[
                        "MRR"
                    ]
                    for row in cpu_metric_rows
                }
            ),

        "cpu_unique_type_MRR_values":
            sorted(
                {
                    row[
                        "type_MRR"
                    ]
                    for row in cpu_metric_rows
                }
            ),

        "deterministic_probe":
            deterministic_probe,
    }

    save_json(
        out_root
        / "diagnostic_summary.json",
        summary,
    )

    print()
    print("=" * 76)
    print(
        "REPRODUCTION DIAGNOSTIC COMPLETED"
    )
    print("=" * 76)

    print(
        out_root
        / "diagnostic_summary.json"
    )

    print(
        out_root
        / "gpu_encode_repeats.csv"
    )

    print(
        out_root
        / "gpu_metric_repeats.csv"
    )

    print(
        out_root
        / "cpu_encode_repeats.csv"
    )

    print(
        out_root
        / "cpu_metric_repeats.csv"
    )


if __name__ == "__main__":
    main()
