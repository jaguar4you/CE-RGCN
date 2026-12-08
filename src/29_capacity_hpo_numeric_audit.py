from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path(
    "results/"
    "capacity_matched_controls/"
    "hpo"
)

CONTROLS = [
    "R-GCN-PM-B",
    "CompGCN-PM-B",
    "R-GCN-PM-F",
    "CompGCN-PM-F",
]


def load_json(path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def is_finite_number(x):
    return (
        isinstance(
            x,
            (int, float),
        )
        and
        math.isfinite(
            float(x)
        )
    )


def main():

    print(
        "=" * 78
    )

    print(
        "CAPACITY-CONTROL HPO "
        "NUMERICAL AUDIT"
    )

    print(
        "=" * 78
    )

    total_trials = 0
    suspicious_trials = []
    clean_trials = []

    for control in CONTROLS:

        print()
        print(
            f"[{control}]"
        )

        control_rows = []

        for trial_id in range(20):

            trial_dir = (
                ROOT
                / control
                / f"trial_{trial_id:02d}"
            )

            result_path = (
                trial_dir
                / "result.json"
            )

            history_path = (
                trial_dir
                / "training_history.json"
            )

            if not result_path.exists():
                raise FileNotFoundError(
                    result_path
                )

            if not history_path.exists():
                raise FileNotFoundError(
                    history_path
                )

            result = load_json(
                result_path
            )

            history = load_json(
                history_path
            )

            total_trials += 1

            issues = []

            best_mrr = result.get(
                "best_val_mrr"
            )

            if not is_finite_number(
                best_mrr
            ):
                issues.append(
                    "nonfinite_best_val_mrr"
                )

            if (
                is_finite_number(
                    best_mrr
                )
                and
                float(best_mrr)
                >= 0.999999
            ):
                issues.append(
                    "perfect_or_near_perfect_val_mrr"
                )

            nonfinite_loss_epochs = []
            nonfinite_val_epochs = []

            for row in history:

                epoch = row.get(
                    "epoch"
                )

                if "train_loss" in row:

                    if not is_finite_number(
                        row["train_loss"]
                    ):
                        nonfinite_loss_epochs.append(
                            epoch
                        )

                if "val_mrr" in row:

                    if not is_finite_number(
                        row["val_mrr"]
                    ):
                        nonfinite_val_epochs.append(
                            epoch
                        )

            if nonfinite_loss_epochs:
                issues.append(
                    "nonfinite_train_loss"
                )

            if nonfinite_val_epochs:
                issues.append(
                    "nonfinite_val_mrr"
                )

            row = {
                "control":
                    control,

                "trial_id":
                    trial_id,

                "best_val_mrr":
                    best_mrr,

                "best_epoch":
                    result.get(
                        "best_epoch"
                    ),

                "lr":
                    result[
                        "optimization_config"
                    ].get(
                        "lr"
                    ),

                "batch_size":
                    result[
                        "optimization_config"
                    ].get(
                        "batch_size"
                    ),

                "dropout":
                    result[
                        "optimization_config"
                    ].get(
                        "dropout"
                    ),

                "label_smoothing":
                    result[
                        "optimization_config"
                    ].get(
                        "label_smoothing"
                    ),

                "weight_decay":
                    result[
                        "optimization_config"
                    ].get(
                        "weight_decay"
                    ),

                "nonfinite_loss_epochs":
                    nonfinite_loss_epochs,

                "nonfinite_val_epochs":
                    nonfinite_val_epochs,

                "issues":
                    issues,
            }

            control_rows.append(
                row
            )

            if issues:
                suspicious_trials.append(
                    row
                )
            else:
                clean_trials.append(
                    row
                )

        control_rows.sort(
            key=lambda x:
                (
                    0
                    if not x["issues"]
                    else 1,
                    -float(
                        x["best_val_mrr"]
                    )
                    if is_finite_number(
                        x["best_val_mrr"]
                    )
                    else 0.0,
                )
        )

        print(
            "Best clean candidates:"
        )

        shown = 0

        for row in control_rows:

            if row["issues"]:
                continue

            print(
                f"  trial={row['trial_id']:02d} "
                f"val_MRR={row['best_val_mrr']:.6f} "
                f"epoch={row['best_epoch']} "
                f"lr={row['lr']} "
                f"batch={row['batch_size']} "
                f"dropout={row['dropout']} "
                f"smoothing="
                f"{row['label_smoothing']} "
                f"wd={row['weight_decay']}"
            )

            shown += 1

            if shown >= 5:
                break

        print(
            "Suspicious trials:"
        )

        for row in control_rows:

            if not row["issues"]:
                continue

            print(
                f"  trial={row['trial_id']:02d} "
                f"val_MRR="
                f"{row['best_val_mrr']} "
                f"lr={row['lr']} "
                f"issues="
                f"{','.join(row['issues'])} "
                f"nonfinite_loss_epochs="
                f"{row['nonfinite_loss_epochs'][:10]}"
            )

    print()

    print(
        "=" * 78
    )

    print(
        "AUDIT SUMMARY"
    )

    print(
        "=" * 78
    )

    print(
        f"total_trials="
        f"{total_trials}"
    )

    print(
        f"clean_trials="
        f"{len(clean_trials)}"
    )

    print(
        f"suspicious_trials="
        f"{len(suspicious_trials)}"
    )

    print()

    if suspicious_trials:

        print(
            "[CHECK] Suspicious HPO trials "
            "detected."
        )

        print(
            "Do NOT use selected_controls.json "
            "for main runs yet."
        )

    else:

        print(
            "[PASS] No numerical anomaly "
            "found in stored histories."
        )


if __name__ == "__main__":
    main()