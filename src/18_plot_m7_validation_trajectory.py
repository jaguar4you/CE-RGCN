from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODELS = ["CE-RGCN", "CE-RGCN-B"]
BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]

REQUIRED_COLUMNS = {
    "benchmark_seed",
    "training_seed",
    "model",
    "epoch",
    "train_loss",
    "val_mrr",
    "is_best_epoch",
}


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {
        "true", "1", "yes"
    }


def load_csv(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise RuntimeError(
                "CSV header is missing."
            )

        missing = (
            REQUIRED_COLUMNS
            - set(reader.fieldnames)
        )

        if missing:
            raise RuntimeError(
                f"Missing columns: "
                f"{sorted(missing)}"
            )

        rows = list(reader)

    if not rows:
        raise RuntimeError(
            "validation_trajectory.csv is empty."
        )

    return rows


def validate_and_group(rows):
    grouped = {
        model: defaultdict(list)
        for model in MODELS
    }

    seen = set()

    for row in rows:
        model = row["model"]

        if model not in MODELS:
            continue

        bseed = int(
            row["benchmark_seed"]
        )

        tseed = int(
            row["training_seed"]
        )

        epoch = int(
            row["epoch"]
        )

        train_loss = float(
            row["train_loss"]
        )

        val_mrr = float(
            row["val_mrr"]
        )

        is_best = parse_bool(
            row["is_best_epoch"]
        )

        if (
            bseed
            not in BENCHMARK_SEEDS
        ):
            raise RuntimeError(
                f"Unexpected benchmark seed: "
                f"{bseed}"
            )

        if (
            tseed
            not in TRAINING_SEEDS
        ):
            raise RuntimeError(
                f"Unexpected training seed: "
                f"{tseed}"
            )

        if epoch <= 0:
            raise RuntimeError(
                f"Invalid epoch: {epoch}"
            )

        if (
            not math.isfinite(
                train_loss
            )
            or not math.isfinite(
                val_mrr
            )
        ):
            raise RuntimeError(
                "Non-finite numeric value."
            )

        key = (
            model,
            bseed,
            tseed,
            epoch,
        )

        if key in seen:
            raise RuntimeError(
                f"Duplicate row: {key}"
            )

        seen.add(key)

        grouped[
            model
        ][
            (bseed, tseed)
        ].append(
            {
                "epoch":
                    epoch,

                "train_loss":
                    train_loss,

                "val_mrr":
                    val_mrr,

                "is_best":
                    is_best,
            }
        )

    expected_runs = {
        (
            bseed,
            tseed,
        )
        for bseed
        in BENCHMARK_SEEDS
        for tseed
        in TRAINING_SEEDS
    }

    for model in MODELS:

        actual_runs = set(
            grouped[
                model
            ]
        )

        if (
            actual_runs
            != expected_runs
        ):
            raise RuntimeError(
                f"{model}: "
                "run coverage mismatch"
            )

        for run_key, records in (
            grouped[
                model
            ].items()
        ):

            records.sort(
                key=lambda x:
                x["epoch"]
            )

            epochs = [
                x["epoch"]
                for x in records
            ]

            if any(
                b <= a
                for a, b
                in zip(
                    epochs,
                    epochs[1:],
                )
            ):
                raise RuntimeError(
                    f"{model} {run_key}: "
                    "epochs are not "
                    "strictly increasing"
                )

            best_rows = [
                x
                for x in records
                if x["is_best"]
            ]

            if len(
                best_rows
            ) != 1:
                raise RuntimeError(
                    f"{model} {run_key}: "
                    "expected exactly "
                    "one best epoch"
                )

            maximum = max(
                x["val_mrr"]
                for x in records
            )

            if abs(
                best_rows[0][
                    "val_mrr"
                ]
                - maximum
            ) > 1e-12:
                raise RuntimeError(
                    f"{model} {run_key}: "
                    "best marker does not "
                    "match max validation MRR"
                )

    return grouped


def median(values):
    values = sorted(
        values
    )

    n = len(
        values
    )

    if n % 2:
        return float(
            values[
                n // 2
            ]
        )

    return (
        values[
            n // 2 - 1
        ]
        + values[
            n // 2
        ]
    ) / 2.0


def summarize(grouped):
    output = []

    for model in MODELS:

        best_epochs = []
        best_values = []
        terminal_values = []
        declines = []

        for records in (
            grouped[
                model
            ].values()
        ):

            best = next(
                x
                for x in records
                if x["is_best"]
            )

            terminal = (
                records[-1]
            )

            best_epochs.append(
                best[
                    "epoch"
                ]
            )

            best_values.append(
                best[
                    "val_mrr"
                ]
            )

            terminal_values.append(
                terminal[
                    "val_mrr"
                ]
            )

            declines.append(
                best[
                    "val_mrr"
                ]
                - terminal[
                    "val_mrr"
                ]
            )

        output.append(
            {
                "model":
                    model,

                "runs":
                    len(
                        best_epochs
                    ),

                "median_best_epoch":
                    median(
                        best_epochs
                    ),

                "mean_best_val_mrr":
                    sum(
                        best_values
                    )
                    / len(
                        best_values
                    ),

                "mean_terminal_val_mrr":
                    sum(
                        terminal_values
                    )
                    / len(
                        terminal_values
                    ),

                "mean_post_best_decline":
                    sum(
                        declines
                    )
                    / len(
                        declines
                    ),

                "max_post_best_decline":
                    max(
                        declines
                    ),
            }
        )

    return output


def write_summary(
    path: Path,
    rows,
):
    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def draw_figure(
    grouped,
    pdf_path: Path,
    png_path: Path,
):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.2),
        sharey=True,
    )

    for ax, model in zip(
        axes,
        MODELS,
    ):

        for (
            bseed,
            tseed,
        ), records in sorted(
            grouped[
                model
            ].items()
        ):

            epochs = [
                x["epoch"]
                for x in records
            ]

            val_mrr = [
                x["val_mrr"]
                for x in records
            ]

            best = next(
                x
                for x in records
                if x["is_best"]
            )

            ax.plot(
                epochs,
                val_mrr,
                linewidth=1.0,
                alpha=0.70,
                label=(
                    f"B{bseed}/"
                    f"T{tseed}"
                ),
            )

            ax.scatter(
                [
                    best[
                        "epoch"
                    ]
                ],
                [
                    best[
                        "val_mrr"
                    ]
                ],
                s=28,
                marker="o",
                zorder=3,
            )

        ax.set_title(
            model
        )

        ax.set_xlabel(
            "Training epoch"
        )

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.tick_params(
            direction="in"
        )

    axes[0].set_ylabel(
        "Validation MRR"
    )

    handles, labels = (
        axes[0]
        .get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(
            0.5,
            -0.02,
        ),
        fontsize=8,
    )

    fig.tight_layout(
        rect=(
            0,
            0.12,
            1,
            1,
        )
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=(
            "results/"
            "capacity_overfit_audit/"
            "validation_trajectory.csv"
        ),
    )

    parser.add_argument(
        "--out-dir",
        default=(
            "results/"
            "capacity_overfit_audit/"
            "figures"
        ),
    )

    args = parser.parse_args()

    input_path = Path(
        args.input
    )

    out_dir = Path(
        args.out_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = load_csv(
        input_path
    )

    grouped = (
        validate_and_group(
            rows
        )
    )

    summary = summarize(
        grouped
    )

    pdf_path = (
        out_dir
        / "m7_validation_trajectories.pdf"
    )

    png_path = (
        out_dir
        / "m7_validation_trajectories.png"
    )

    summary_path = (
        out_dir
        / "m7_validation_trajectory_summary.csv"
    )

    write_summary(
        summary_path,
        summary,
    )

    draw_figure(
        grouped,
        pdf_path,
        png_path,
    )

    print(
        "=" * 78
    )

    print(
        "M7 VALIDATION-TRAJECTORY "
        "FIGURE PASSED"
    )

    print(
        "=" * 78
    )

    for row in summary:

        print(
            f"{row['model']:10s} "
            f"runs="
            f"{row['runs']} "
            f"median_best_epoch="
            f"{row['median_best_epoch']:.1f} "
            f"mean_best_val="
            f"{row['mean_best_val_mrr']:.6f} "
            f"mean_terminal_val="
            f"{row['mean_terminal_val_mrr']:.6f} "
            f"mean_decline="
            f"{row['mean_post_best_decline']:.6f} "
            f"max_decline="
            f"{row['max_post_best_decline']:.6f}"
        )

    print()

    print(
        "Outputs:"
    )

    print(
        pdf_path
    )

    print(
        png_path
    )

    print(
        summary_path
    )


if __name__ == "__main__":
    main()