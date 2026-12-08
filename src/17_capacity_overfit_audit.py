from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import List


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]

MODELS = [
    "ComplEx",
    "R-GCN",
    "CE-RGCN",
    "CE-RGCN-B",
]

EXPECTED_PARAMS = {
    "ComplEx": 498176,
    "R-GCN": 774756,
    "CE-RGCN": 6658560,
    "CE-RGCN-B": 1678560,
}

TRAIN_TRIPLES = 10059
TOL = 1e-12


def read_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def write_csv(
    path: Path,
    rows: List[dict],
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not rows:
        path.write_text(
            "",
            encoding="utf-8",
        )
        return

    fields = []
    seen = set()

    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="raise",
        )
        writer.writeheader()
        writer.writerows(rows)


def write_json(
    path: Path,
    obj,
):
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


def root_for_model(
    model: str,
    main_root: Path,
    converged_root: Path,
) -> Path:

    if model == "R-GCN":
        return main_root

    return converged_root


def model_dir(
    root: Path,
    benchmark_seed: int,
    training_seed: int,
    model: str,
) -> Path:

    return (
        root
        / f"benchmark_{benchmark_seed}"
        / f"train_{training_seed}"
        / model
    )


def finite_number(value) -> bool:

    return (
        isinstance(
            value,
            (int, float),
        )
        and math.isfinite(
            float(value)
        )
    )


def sample_sd(
    values: List[float],
) -> float:

    if len(values) < 2:
        return 0.0

    return statistics.stdev(
        values
    )


def median(
    values: List[float],
) -> float:

    return float(
        statistics.median(
            values
        )
    )


def audit_run(
    run_dir: Path,
    benchmark_seed: int,
    training_seed: int,
    model: str,
):
    metrics_path = (
        run_dir
        / "metrics.json"
    )

    history_path = (
        run_dir
        / "training_history.json"
    )

    config_path = (
        run_dir
        / "config.json"
    )

    checkpoint_path = (
        run_dir
        / "checkpoint.pt"
    )

    for path in (
        metrics_path,
        history_path,
        config_path,
        checkpoint_path,
    ):
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    metrics = read_json(
        metrics_path
    )

    history = read_json(
        history_path
    )

    config = read_json(
        config_path
    )

    if (
        not isinstance(
            history,
            list,
        )
        or not history
    ):
        raise RuntimeError(
            f"{history_path}: "
            "training history must be "
            "a non-empty list"
        )

    run_metadata = (
        metrics.get(
            "run",
            {},
        )
    )

    if (
        run_metadata.get(
            "model"
        )
        != model
    ):
        raise RuntimeError(
            f"{metrics_path}: "
            f"stored model="
            f"{run_metadata.get('model')!r}, "
            f"expected={model!r}"
        )

    if int(
        run_metadata.get(
            "training_seed",
            -1,
        )
    ) != training_seed:
        raise RuntimeError(
            f"{metrics_path}: "
            "training seed mismatch"
        )

    parameter_count = int(
        metrics.get(
            "parameters",
            -1,
        )
    )

    if (
        parameter_count
        != EXPECTED_PARAMS[
            model
        ]
    ):
        raise RuntimeError(
            f"{metrics_path}: "
            f"parameters="
            f"{parameter_count}, "
            f"expected="
            f"{EXPECTED_PARAMS[model]}"
        )

    training_metrics = (
        metrics.get(
            "training",
            {},
        )
    )

    best_val_mrr = float(
        training_metrics[
            "best_val_mrr"
        ]
    )

    best_epoch = int(
        training_metrics[
            "best_epoch"
        ]
    )

    test_mrr = float(
        metrics[
            "unconstrained"
        ][
            "MRR"
        ]
    )

    if not all(
        finite_number(x)
        for x in (
            best_val_mrr,
            best_epoch,
            test_mrr,
        )
    ):
        raise RuntimeError(
            f"{metrics_path}: "
            "non-finite stored metric"
        )

    epoch_rows = []
    validation_rows = []

    previous_epoch = 0

    for record in history:

        if (
            "epoch" not in record
            or "train_loss"
            not in record
        ):
            raise RuntimeError(
                f"{history_path}: "
                "history record missing "
                "epoch/train_loss"
            )

        epoch = int(
            record[
                "epoch"
            ]
        )

        train_loss = float(
            record[
                "train_loss"
            ]
        )

        if (
            epoch
            <= previous_epoch
        ):
            raise RuntimeError(
                f"{history_path}: "
                "epochs are not "
                "strictly increasing"
            )

        previous_epoch = epoch

        if not finite_number(
            train_loss
        ):
            raise RuntimeError(
                f"{history_path}: "
                f"non-finite train_loss "
                f"at epoch={epoch}"
            )

        epoch_row = {
            "benchmark_seed":
                benchmark_seed,

            "training_seed":
                training_seed,

            "model":
                model,

            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "val_mrr":
                "",
        }

        if (
            "val_mrr"
            in record
        ):
            val_mrr = float(
                record[
                    "val_mrr"
                ]
            )

            if not finite_number(
                val_mrr
            ):
                raise RuntimeError(
                    f"{history_path}: "
                    f"non-finite val_mrr "
                    f"at epoch={epoch}"
                )

            epoch_row[
                "val_mrr"
            ] = val_mrr

            validation_rows.append(
                {
                    "epoch":
                        epoch,

                    "train_loss":
                        train_loss,

                    "val_mrr":
                        val_mrr,
                }
            )

        epoch_rows.append(
            epoch_row
        )

    if not validation_rows:
        raise RuntimeError(
            f"{history_path}: "
            "no validation records"
        )

    history_best_val = max(
        row[
            "val_mrr"
        ]
        for row in (
            validation_rows
        )
    )

    # This reproduces engine.py exactly:
    # max epoch among records whose val_mrr
    # equals the stored best value.
    history_best_epoch = max(
        row[
            "epoch"
        ]
        for row in (
            validation_rows
        )
        if row[
            "val_mrr"
        ] == history_best_val
    )

    if abs(
        history_best_val
        - best_val_mrr
    ) > TOL:
        raise RuntimeError(
            f"{history_path}: "
            "best_val_mrr mismatch: "
            f"history="
            f"{history_best_val}, "
            f"metrics="
            f"{best_val_mrr}"
        )

    if (
        history_best_epoch
        != best_epoch
    ):
        raise RuntimeError(
            f"{history_path}: "
            "best_epoch mismatch: "
            f"history="
            f"{history_best_epoch}, "
            f"metrics="
            f"{best_epoch}"
        )

    max_epochs = int(
        config.get(
            "max_epochs",
            previous_epoch,
        )
    )

    eval_every = int(
        config.get(
            "eval_every",
            5,
        )
    )

    patience = int(
        config.get(
            "patience",
            10,
        )
    )

    terminal_validation = (
        validation_rows[-1]
    )

    terminal_val_mrr = float(
        terminal_validation[
            "val_mrr"
        ]
    )

    terminal_validation_epoch = int(
        terminal_validation[
            "epoch"
        ]
    )

    best_validation_indices = [
        index
        for index, row
        in enumerate(
            validation_rows
        )
        if row[
            "epoch"
        ] == best_epoch
    ]

    if not best_validation_indices:
        raise RuntimeError(
            f"{history_path}: "
            "best epoch not found "
            "in validation records"
        )

    best_validation_index = (
        best_validation_indices[-1]
    )

    post_best_eval_points = (
        len(
            validation_rows
        )
        - best_validation_index
        - 1
    )

    post_best_val_decline = (
        best_val_mrr
        - terminal_val_mrr
    )

    stopped_before_max_epochs = (
        previous_epoch
        < max_epochs
    )

    best_epoch_train_loss = float(
        next(
            row[
                "train_loss"
            ]
            for row
            in validation_rows
            if row[
                "epoch"
            ] == best_epoch
        )
    )

    terminal_train_loss = float(
        terminal_validation[
            "train_loss"
        ]
    )

    # This is deliberately NOT called a
    # "train-validation loss gap".
    # The quantities are both MRR here:
    # validation MRR vs test MRR.
    val_minus_test_mrr = (
        best_val_mrr
        - test_mrr
    )

    summary = {
        "benchmark_seed":
            benchmark_seed,

        "training_seed":
            training_seed,

        "model":
            model,

        "checkpoint_root":
            str(
                run_dir.parents[2]
            ),

        "parameters":
            parameter_count,

        "parameters_per_train_triple":
            (
                parameter_count
                / TRAIN_TRIPLES
            ),

        "best_val_mrr":
            best_val_mrr,

        "best_epoch":
            best_epoch,

        "test_mrr":
            test_mrr,

        "val_minus_test_mrr":
            val_minus_test_mrr,

        "last_history_epoch":
            previous_epoch,

        "last_validation_epoch":
            terminal_validation_epoch,

        "terminal_val_mrr":
            terminal_val_mrr,

        "post_best_val_decline":
            post_best_val_decline,

        "post_best_eval_points":
            post_best_eval_points,

        "best_epoch_train_loss":
            best_epoch_train_loss,

        "terminal_train_loss":
            terminal_train_loss,

        "max_epochs":
            max_epochs,

        "eval_every":
            eval_every,

        "patience":
            patience,

        "stopped_before_max_epochs":
            stopped_before_max_epochs,

        "history_records":
            len(
                history
            ),

        "validation_records":
            len(
                validation_rows
            ),

        "pass":
            True,
    }

    validation_output = []

    for row in (
        validation_rows
    ):
        validation_output.append(
            {
                "benchmark_seed":
                    benchmark_seed,

                "training_seed":
                    training_seed,

                "model":
                    model,

                "epoch":
                    row[
                        "epoch"
                    ],

                "train_loss":
                    row[
                        "train_loss"
                    ],

                "val_mrr":
                    row[
                        "val_mrr"
                    ],

                "is_best_epoch":
                    (
                        row[
                            "epoch"
                        ]
                        == best_epoch
                    ),
            }
        )

    return (
        summary,
        epoch_rows,
        validation_output,
    )


def aggregate_model(
    rows: List[dict],
    model: str,
):
    selected = [
        row
        for row in rows
        if row[
            "model"
        ] == model
    ]

    if len(
        selected
    ) != 10:
        raise RuntimeError(
            f"{model}: "
            f"run count="
            f"{len(selected)}, "
            "expected=10"
        )

    parameter_counts = {
        int(
            row[
                "parameters"
            ]
        )
        for row in (
            selected
        )
    }

    if len(
        parameter_counts
    ) != 1:
        raise RuntimeError(
            f"{model}: "
            "parameter count varies "
            "across runs"
        )

    parameter_count = next(
        iter(
            parameter_counts
        )
    )

    test_mrrs = [
        float(
            row[
                "test_mrr"
            ]
        )
        for row in selected
    ]

    best_val_mrrs = [
        float(
            row[
                "best_val_mrr"
            ]
        )
        for row in selected
    ]

    best_epochs = [
        float(
            row[
                "best_epoch"
            ]
        )
        for row in selected
    ]

    final_epochs = [
        float(
            row[
                "last_history_epoch"
            ]
        )
        for row in selected
    ]

    declines = [
        float(
            row[
                "post_best_val_decline"
            ]
        )
        for row in selected
    ]

    val_test_differences = [
        float(
            row[
                "val_minus_test_mrr"
            ]
        )
        for row in selected
    ]

    return {
        "model":
            model,

        "runs":
            len(
                selected
            ),

        "parameters":
            parameter_count,

        "parameters_per_train_triple":
            (
                parameter_count
                / TRAIN_TRIPLES
            ),

        "test_mrr_mean":
            statistics.mean(
                test_mrrs
            ),

        "test_mrr_sd":
            sample_sd(
                test_mrrs
            ),

        "best_val_mrr_mean":
            statistics.mean(
                best_val_mrrs
            ),

        "best_val_mrr_sd":
            sample_sd(
                best_val_mrrs
            ),

        "best_epoch_mean":
            statistics.mean(
                best_epochs
            ),

        "best_epoch_median":
            median(
                best_epochs
            ),

        "last_epoch_mean":
            statistics.mean(
                final_epochs
            ),

        "post_best_val_decline_mean":
            statistics.mean(
                declines
            ),

        "post_best_val_decline_max":
            max(
                declines
            ),

        "val_minus_test_mrr_mean":
            statistics.mean(
                val_test_differences
            ),

        "val_minus_test_mrr_abs_mean":
            statistics.mean(
                abs(x)
                for x in (
                    val_test_differences
                )
            ),

        "early_stopped_runs":
            sum(
                bool(
                    row[
                        "stopped_before_max_epochs"
                    ]
                )
                for row in (
                    selected
                )
            ),

        "runs_with_terminal_val_below_best":
            sum(
                float(
                    row[
                        "post_best_val_decline"
                    ]
                ) > TOL
                for row in (
                    selected
                )
            ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--main-root",
        default="results/main",
    )

    parser.add_argument(
        "--converged-root",
        default="results/main_converged",
    )

    parser.add_argument(
        "--out",
        default=(
            "results/"
            "capacity_overfit_audit"
        ),
    )

    args = parser.parse_args()

    main_root = Path(
        args.main_root
    )

    converged_root = Path(
        args.converged_root
    )

    out_root = Path(
        args.out
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print(
        "M7 CAPACITY / OVERFITTING "
        "AUDIT - NO TRAINING"
    )
    print("=" * 78)

    print(
        "R-GCN root:",
        main_root,
    )

    print(
        "ComplEx/CE root:",
        converged_root,
    )

    print(
        "models:",
        MODELS,
    )

    print()

    run_rows = []
    epoch_rows = []
    validation_rows = []

    for benchmark_seed in (
        BENCHMARK_SEEDS
    ):

        for training_seed in (
            TRAINING_SEEDS
        ):

            for model in (
                MODELS
            ):

                selected_root = (
                    root_for_model(
                        model,
                        main_root,
                        converged_root,
                    )
                )

                directory = model_dir(
                    selected_root,
                    benchmark_seed,
                    training_seed,
                    model,
                )

                (
                    summary,
                    epochs,
                    validations,
                ) = audit_run(
                    directory,
                    benchmark_seed,
                    training_seed,
                    model,
                )

                run_rows.append(
                    summary
                )

                epoch_rows.extend(
                    epochs
                )

                validation_rows.extend(
                    validations
                )

                print(
                    f"[PASS] "
                    f"benchmark="
                    f"{benchmark_seed} "
                    f"train="
                    f"{training_seed} "
                    f"model="
                    f"{model} "
                    f"params="
                    f"{summary['parameters']} "
                    f"best_epoch="
                    f"{summary['best_epoch']} "
                    f"best_val="
                    f"{summary['best_val_mrr']:.6f} "
                    f"test="
                    f"{summary['test_mrr']:.6f} "
                    f"last_epoch="
                    f"{summary['last_history_epoch']} "
                    f"post_best_decline="
                    f"{summary['post_best_val_decline']:.6f}",
                    flush=True,
                )

    expected_runs = (
        len(
            BENCHMARK_SEEDS
        )
        * len(
            TRAINING_SEEDS
        )
        * len(
            MODELS
        )
    )

    if (
        len(
            run_rows
        )
        != expected_runs
    ):
        raise RuntimeError(
            f"run rows="
            f"{len(run_rows)}, "
            f"expected="
            f"{expected_runs}"
        )

    expected_keys = {
        (
            benchmark_seed,
            training_seed,
            model,
        )
        for benchmark_seed
        in BENCHMARK_SEEDS
        for training_seed
        in TRAINING_SEEDS
        for model
        in MODELS
    }

    actual_keys = {
        (
            int(
                row[
                    "benchmark_seed"
                ]
            ),
            int(
                row[
                    "training_seed"
                ]
            ),
            row[
                "model"
            ],
        )
        for row in (
            run_rows
        )
    }

    if (
        actual_keys
        != expected_keys
    ):
        raise RuntimeError(
            "Run combination "
            "coverage mismatch"
        )

    model_rows = [
        aggregate_model(
            run_rows,
            model,
        )
        for model in (
            MODELS
        )
    ]

    ce_rgcn = next(
        row
        for row in (
            model_rows
        )
        if row[
            "model"
        ] == "CE-RGCN"
    )

    ce_rgcn_b = next(
        row
        for row in (
            model_rows
        )
        if row[
            "model"
        ] == "CE-RGCN-B"
    )

    parameter_reduction = (
        1.0
        - (
            ce_rgcn_b[
                "parameters"
            ]
            / ce_rgcn[
                "parameters"
            ]
        )
    )

    capacity_comparison = {
        "ce_rgcn_parameters":
            ce_rgcn[
                "parameters"
            ],

        "ce_rgcn_b_parameters":
            ce_rgcn_b[
                "parameters"
            ],

        "parameter_reduction_fraction":
            parameter_reduction,

        "parameter_reduction_percent":
            (
                100.0
                * parameter_reduction
            ),

        "ce_rgcn_test_mrr_mean":
            ce_rgcn[
                "test_mrr_mean"
            ],

        "ce_rgcn_b_test_mrr_mean":
            ce_rgcn_b[
                "test_mrr_mean"
            ],

        "ce_rgcn_b_minus_ce_rgcn_mrr":
            (
                ce_rgcn_b[
                    "test_mrr_mean"
                ]
                - ce_rgcn[
                    "test_mrr_mean"
                ]
            ),

        "ce_rgcn_b_relative_mrr_change":
            (
                (
                    ce_rgcn_b[
                        "test_mrr_mean"
                    ]
                    - ce_rgcn[
                        "test_mrr_mean"
                    ]
                )
                / ce_rgcn[
                    "test_mrr_mean"
                ]
            ),
    }

    write_csv(
        out_root
        / "run_audit.csv",
        run_rows,
    )

    write_csv(
        out_root
        / "epoch_history.csv",
        epoch_rows,
    )

    write_csv(
        out_root
        / "validation_trajectory.csv",
        validation_rows,
    )

    write_csv(
        out_root
        / "model_capacity_summary.csv",
        model_rows,
    )

    write_json(
        out_root
        / "capacity_comparison.json",
        capacity_comparison,
    )

    write_json(
        out_root
        / "protocol.json",
        {
            "phase":
                "M7_capacity_overfitting_audit",

            "training_performed":
                False,

            "benchmark_seeds":
                BENCHMARK_SEEDS,

            "training_seeds":
                TRAINING_SEEDS,

            "models":
                MODELS,

            "model_roots": {
                "ComplEx":
                    str(
                        converged_root
                    ),

                "R-GCN":
                    str(
                        main_root
                    ),

                "CE-RGCN":
                    str(
                        converged_root
                    ),

                "CE-RGCN-B":
                    str(
                        converged_root
                    ),
            },

            "history_schema": {
                "every_epoch": [
                    "epoch",
                    "train_loss",
                ],

                "validation_epochs": [
                    "val_mrr",
                ],
            },

            "hard_checks": [
                (
                    "40 exact "
                    "benchmark/training/model "
                    "combinations"
                ),
                (
                    "parameter counts match "
                    "the final audited values"
                ),
                (
                    "metrics best_val_mrr "
                    "equals the maximum "
                    "stored validation MRR"
                ),
                (
                    "metrics best_epoch "
                    "matches the epoch "
                    "encoded by engine.py"
                ),
                (
                    "epochs strictly increase "
                    "and all stored values "
                    "are finite"
                ),
            ],

            "interpretation_guardrail":
                (
                    "train_loss and val_mrr "
                    "are different metrics "
                    "and are not interpreted "
                    "as a train-validation "
                    "loss gap"
                ),

            "pass":
                True,
        },
    )

    print()
    print("=" * 78)
    print(
        "MODEL CAPACITY SUMMARY"
    )
    print("=" * 78)

    for row in (
        model_rows
    ):
        print(
            f"{row['model']:10s} "
            f"params="
            f"{row['parameters']:8d} "
            f"params/triple="
            f"{row['parameters_per_train_triple']:.2f} "
            f"test MRR="
            f"{row['test_mrr_mean']:.6f}"
            f"±"
            f"{row['test_mrr_sd']:.6f} "
            f"best_epoch median="
            f"{row['best_epoch_median']:.1f} "
            f"early_stop="
            f"{row['early_stopped_runs']}/10 "
            f"mean post-best val decline="
            f"{row['post_best_val_decline_mean']:.6f}"
        )

    print()
    print(
        "CE-RGCN-B vs CE-RGCN:"
    )

    print(
        "  parameter reduction = "
        f"{capacity_comparison['parameter_reduction_percent']:.2f}%"
    )

    print(
        "  mean test MRR difference = "
        f"{capacity_comparison['ce_rgcn_b_minus_ce_rgcn_mrr']:+.6f}"
    )

    print()
    print(
        "M7 CAPACITY / OVERFITTING "
        "AUDIT PASSED"
    )

    print(
        "No model training was performed."
    )

    print()
    print(
        "Outputs:"
    )

    print(
        out_root
        / "run_audit.csv"
    )

    print(
        out_root
        / "model_capacity_summary.csv"
    )

    print(
        out_root
        / "validation_trajectory.csv"
    )

    print(
        out_root
        / "epoch_history.csv"
    )

    print(
        out_root
        / "capacity_comparison.json"
    )

    print(
        out_root
        / "protocol.json"
    )


if __name__ == "__main__":
    main()