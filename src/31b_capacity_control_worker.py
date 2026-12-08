from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch


CLEAN_TRIALS = {
    "R-GCN-PM-B": ("R-GCN", 11),
    "CompGCN-PM-B": ("CompGCN", 11),
    "R-GCN-PM-F": ("R-GCN", 9),
    "CompGCN-PM-F": ("CompGCN", 11),
}


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path: Path, obj):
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


def validate_hpo_trial(
    result,
    history,
    control,
):
    if result.get("status") != "PASS":
        raise RuntimeError(
            f"{control}: selected HPO trial is not PASS"
        )

    val = float(
        result["best_val_mrr"]
    )

    if (
        not math.isfinite(val)
        or val >= 0.999999
    ):
        raise RuntimeError(
            f"{control}: degenerate HPO trial: {val}"
        )

    if result.get("test_scored") is not False:
        raise RuntimeError(
            f"{control}: HPO trial used test data"
        )

    for row in history:

        if "train_loss" in row:
            if not math.isfinite(
                float(row["train_loss"])
            ):
                raise RuntimeError(
                    f"{control}: non-finite train loss"
                )

        if "val_mrr" in row:
            if not math.isfinite(
                float(row["val_mrr"])
            ):
                raise RuntimeError(
                    f"{control}: non-finite validation MRR"
                )


def validation_score_guard(
    model,
    data,
    device,
    batch_size=32,
):
    """
    Catastrophic score-collapse guard.

    The test set is not evaluated until this
    validation-only check has passed.
    """

    model.eval()

    triples = data.valid

    total = 0
    zero_spread = 0
    tied_targets = 0
    nonfinite_scores = 0
    nonfinite_targets = 0
    max_tie_count = 0

    with torch.no_grad():

        cache = model.encode(data)

        for direction in (
            "tail",
            "head",
        ):

            for start in range(
                0,
                len(triples),
                batch_size,
            ):

                x = triples[
                    start:
                    start + batch_size
                ].to(device)

                h = x[:, 0]
                r = x[:, 1]
                t = x[:, 2]

                if direction == "tail":

                    scores = model.score_all_tails(
                        h,
                        r,
                        cache,
                    )

                    target = scores[
                        torch.arange(
                            len(x),
                            device=device,
                        ),
                        t,
                    ]

                else:

                    scores = model.score_all_heads(
                        r,
                        t,
                        cache,
                    )

                    target = scores[
                        torch.arange(
                            len(x),
                            device=device,
                        ),
                        h,
                    ]

                nonfinite_scores += int(
                    (
                        ~torch.isfinite(
                            scores
                        )
                    )
                    .sum()
                    .item()
                )

                nonfinite_targets += int(
                    (
                        ~torch.isfinite(
                            target
                        )
                    )
                    .sum()
                    .item()
                )

                std = scores.std(
                    dim=1,
                    unbiased=False,
                )

                zero_spread += int(
                    (
                        torch.isfinite(std)
                        &
                        (std <= 1e-12)
                    )
                    .sum()
                    .item()
                )

                ties = (
                    scores
                    ==
                    target[:, None]
                ).sum(
                    dim=1
                )

                tied_targets += int(
                    (
                        ties > 1
                    )
                    .sum()
                    .item()
                )

                max_tie_count = max(
                    max_tie_count,
                    int(
                        ties.max().item()
                    ),
                )

                total += len(x)

    zero_rate = (
        zero_spread
        /
        max(total, 1)
    )

    tie_rate = (
        tied_targets
        /
        max(total, 1)
    )

    degenerate = bool(
        nonfinite_scores > 0
        or
        nonfinite_targets > 0
        or
        zero_rate > 0.01
        or
        tie_rate > 0.50
    )

    return {
        "queries":
            total,

        "zero_spread_queries":
            zero_spread,

        "zero_spread_rate":
            zero_rate,

        "target_tied_queries":
            tied_targets,

        "target_tie_rate":
            tie_rate,

        "nonfinite_score_values":
            nonfinite_scores,

        "nonfinite_target_queries":
            nonfinite_targets,

        "max_target_tie_count":
            max_tie_count,

        "degenerate":
            degenerate,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--control",
        required=True,
        choices=sorted(
            CLEAN_TRIALS
        ),
    )

    parser.add_argument(
        "--benchmark-seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--training-seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--data-root",
        default=(
            "data"
        ),
    )

    parser.add_argument(
        "--hpo-root",
        default=(
            "results/"
            "capacity_matched_controls/"
            "hpo"
        ),
    )

    parser.add_argument(
        "--out-root",
        default=(
            "results/"
            "capacity_matched_controls/"
            "main"
        ),
    )

    args = parser.parse_args()

    root = Path.cwd().resolve()

    sys.path.insert(
        0,
        str(
            root / "src"
        ),
    )

    from kgdata import load_kg
    from models import build_model

    from engine import (
        train_model,
        final_metrics,
        save_checkpoint,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable"
        )

    device = torch.device(
        "cuda:0"
    )

    control = args.control

    base_model, trial_id = (
        CLEAN_TRIALS[
            control
        ]
    )

    hpo_dir = (
        root
        / args.hpo_root
        / control
        / f"trial_{trial_id:02d}"
    )

    hpo_result = load_json(
        hpo_dir
        / "result.json"
    )

    hpo_history = load_json(
        hpo_dir
        / "training_history.json"
    )

    validate_hpo_trial(
        hpo_result,
        hpo_history,
        control,
    )

    cfg = hpo_result[
        "config"
    ]

    expected_params = int(
        hpo_result[
            "parameters"
        ]
    )

    data_dir = (
        Path(
            args.data_root
        ).resolve()
        /
        f"seed_{args.benchmark_seed}"
    )

    data = load_kg(
        data_dir
    )

    if (
        data.num_entities != 1923
        or
        data.num_relations != 23
        or
        len(data.train) != 10059
        or
        len(data.valid) != 1257
        or
        len(data.test) != 1257
    ):
        raise RuntimeError(
            "Dataset shape mismatch"
        )

    run_dir = (
        root
        / args.out_root
        / f"benchmark_{args.benchmark_seed}"
        / f"train_{args.training_seed}"
        / control
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_path = (
        run_dir
        / "metrics.json"
    )

    checkpoint_path = (
        run_dir
        / "checkpoint.pt"
    )

    # Existing completed runs are preserved.
    if (
        metrics_path.exists()
        and
        checkpoint_path.exists()
    ):

        old = load_json(
            metrics_path
        )

        if old.get("status") == "PASS":

            print(
                "[SKIP] already PASS: "
                f"{control}, "
                f"benchmark="
                f"{args.benchmark_seed}, "
                f"train="
                f"{args.training_seed}",
                flush=True,
            )

            return

    status_path = (
        run_dir
        / "run_status.json"
    )

    started_at = now_iso()

    save_json(
        status_path,
        {
            "status":
                "RUNNING",

            "started_at":
                started_at,

            "control":
                control,

            "base_model":
                base_model,

            "benchmark_seed":
                args.benchmark_seed,

            "training_seed":
                args.training_seed,

            "hpo_trial":
                trial_id,

            "hpo_val_mrr":
                float(
                    hpo_result[
                        "best_val_mrr"
                    ]
                ),

            "test_scored":
                False,
        },
    )

    print(
        "=" * 88,
        flush=True,
    )

    print(
        "CAPACITY CONTROL SINGLE-RUN WORKER",
        flush=True,
    )

    print(
        "=" * 88,
        flush=True,
    )

    print(
        f"control={control}",
        flush=True,
    )

    print(
        f"benchmark_seed="
        f"{args.benchmark_seed}",
        flush=True,
    )

    print(
        f"training_seed="
        f"{args.training_seed}",
        flush=True,
    )

    print(
        f"hpo_trial={trial_id}",
        flush=True,
    )

    print(
        f"hpo_val_mrr="
        f"{float(hpo_result['best_val_mrr']):.6f}",
        flush=True,
    )

    print(
        "gpu=",
        torch.cuda.get_device_name(0),
        flush=True,
    )

    try:

        set_seed(
            args.training_seed
        )

        model = build_model(
            base_model,
            data.num_entities,
            data.num_relations,
            cfg,
            pretrained=None,
        ).to(device)

        actual_params = int(
            model.parameter_count()
        )

        if (
            actual_params
            != expected_params
        ):
            raise RuntimeError(
                "Parameter mismatch: "
                f"{actual_params} "
                f"!= {expected_params}"
            )

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(
            device
        )

        torch.cuda.synchronize(
            device
        )

        print(
            "[TRAIN START] "
            f"params={actual_params:,} "
            f"max_epochs="
            f"{cfg.get('max_epochs')} "
            f"batch="
            f"{cfg.get('batch_size')} "
            f"lr={cfg.get('lr')}",
            flush=True,
        )

        t0 = (
            time.perf_counter()
        )

        training = train_model(
            model,
            data,
            cfg,
            args.training_seed,
        )

        torch.cuda.synchronize(
            device
        )

        train_seconds = (
            time.perf_counter()
            - t0
        )

        print(
            "[TRAIN END] "
            f"seconds="
            f"{train_seconds:.1f} "
            f"best_epoch="
            f"{training['best_epoch']} "
            f"best_val_mrr="
            f"{training['best_val_mrr']:.6f}",
            flush=True,
        )

        guard = (
            validation_score_guard(
                model,
                data,
                device,
                int(
                    cfg.get(
                        "eval_batch_size",
                        32,
                    )
                ),
            )
        )

        print(
            "[GUARD] "
            f"zero_spread="
            f"{guard['zero_spread_rate']:.6f} "
            f"tie_rate="
            f"{guard['target_tie_rate']:.6f} "
            f"nonfinite="
            f"{guard['nonfinite_score_values']} "
            f"degenerate="
            f"{guard['degenerate']}",
            flush=True,
        )

        if guard[
            "degenerate"
        ]:

            fail = {
                "status":
                    (
                        "FAIL_"
                        "DEGENERATE_"
                        "VALIDATION_SCORES"
                    ),

                "control":
                    control,

                "base_model":
                    base_model,

                "benchmark_seed":
                    args.benchmark_seed,

                "training_seed":
                    args.training_seed,

                "parameters":
                    actual_params,

                "hpo_trial":
                    trial_id,

                "training":
                    {
                        "best_val_mrr":
                            training[
                                "best_val_mrr"
                            ],

                        "best_epoch":
                            training[
                                "best_epoch"
                            ],

                        "seconds":
                            train_seconds,
                    },

                "validation_guard":
                    guard,

                "test_scored":
                    False,
            }

            save_json(
                metrics_path,
                fail,
            )

            save_json(
                run_dir
                / "training_history.json",

                training[
                    "history"
                ],
            )

            save_json(
                run_dir
                / "config.json",
                cfg,
            )

            raise RuntimeError(
                "Validation degeneracy detected. "
                "Test was not scored."
            )

        print(
            "[TEST START]",
            flush=True,
        )

        t1 = (
            time.perf_counter()
        )

        metrics = final_metrics(
            model,
            data,
            int(
                cfg.get(
                    "eval_batch_size",
                    32,
                )
            ),
        )

        torch.cuda.synchronize(
            device
        )

        eval_seconds = (
            time.perf_counter()
            - t1
        )

        peak_gpu_gb = float(
            torch.cuda
            .max_memory_allocated(
                device
            )
            / 1024**3
        )

        output = {
            "status":
                "PASS",

            "control":
                control,

            "base_model":
                base_model,

            "benchmark_seed":
                args.benchmark_seed,

            "training_seed":
                args.training_seed,

            "parameters":
                actual_params,

            "hpo_trial":
                trial_id,

            "hpo_val_mrr":
                float(
                    hpo_result[
                        "best_val_mrr"
                    ]
                ),

            "config":
                cfg,

            "training":
                {
                    "best_val_mrr":
                        training[
                            "best_val_mrr"
                        ],

                    "best_epoch":
                        training[
                            "best_epoch"
                        ],

                    "seconds":
                        train_seconds,

                    "peak_gpu_gb":
                        peak_gpu_gb,
                },

            "validation_guard":
                guard,

            "unconstrained":
                metrics[
                    "unconstrained"
                ],

            "type_constrained":
                metrics[
                    "type_constrained"
                ],

            "evaluation_seconds":
                eval_seconds,

            "test_scored":
                True,

            "finished_at":
                now_iso(),
        }

        save_json(
            metrics_path,
            output,
        )

        save_json(
            run_dir
            / "training_history.json",

            training[
                "history"
            ],
        )

        save_json(
            run_dir
            / "config.json",
            cfg,
        )

        save_checkpoint(
            checkpoint_path,
            model,
            cfg,
            {
                "control":
                    control,

                "benchmark_seed":
                    args.benchmark_seed,

                "training_seed":
                    args.training_seed,

                "metrics":
                    output,
            },
        )

        save_json(
            status_path,
            {
                "status":
                    "PASS",

                "started_at":
                    started_at,

                "finished_at":
                    now_iso(),

                "control":
                    control,

                "benchmark_seed":
                    args.benchmark_seed,

                "training_seed":
                    args.training_seed,

                "MRR":
                    output[
                        "unconstrained"
                    ][
                        "MRR"
                    ],

                "best_epoch":
                    training[
                        "best_epoch"
                    ],

                "test_scored":
                    True,
            },
        )

        print(
            "[PASS] "
            f"MRR="
            f"{output['unconstrained']['MRR']:.6f} "
            f"type_MRR="
            f"{output['type_constrained']['MRR']:.6f} "
            f"best_epoch="
            f"{training['best_epoch']} "
            f"peak="
            f"{peak_gpu_gb:.3f}GB",
            flush=True,
        )

    except Exception as exc:

        failure = {
            "status":
                "FAILED",

            "finished_at":
                now_iso(),

            "control":
                control,

            "benchmark_seed":
                args.benchmark_seed,

            "training_seed":
                args.training_seed,

            "error_type":
                type(exc).__name__,

            "error":
                str(exc),

            "traceback":
                traceback.format_exc(),
        }

        save_json(
            run_dir
            / "worker_failure.json",

            failure,
        )

        try:

            previous = load_json(
                status_path
            )

            save_json(
                status_path,
                {
                    **previous,

                    "status":
                        "FAILED",

                    "finished_at":
                        now_iso(),

                    "error_type":
                        type(exc).__name__,

                    "error":
                        str(exc),
                },
            )

        except Exception:
            pass

        raise


if __name__ == "__main__":
    main()
