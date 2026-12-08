from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import torch


CONTROLS = [
    "R-GCN-PM-B",
    "CompGCN-PM-B",
    "R-GCN-PM-F",
    "CompGCN-PM-F",
]

DEV_BENCHMARK_SEED = 701
TRAINING_SEED = 31027
HPO_SEED = 20261126
NUM_TRIALS = 20


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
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


def make_common_candidates():
    """
    Common optimization search space used for all four
    capacity controls.

    Architecture / capacity fields are NOT searched.
    """

    learning_rates = [
        3e-4,
        1e-3,
        3e-3,
        1e-2,
        3e-2,
    ]

    weight_decays = [
        0.0,
        1e-6,
        1e-5,
        1e-4,
    ]

    dropouts = [
        0.0,
        0.1,
        0.2,
        0.3,
    ]

    batch_sizes = [
        32,
        64,
        128,
        256,
    ]

    label_smoothing = [
        0.0,
        0.05,
        0.1,
    ]

    candidates = []

    for (
        lr,
        wd,
        dropout,
        batch,
        smoothing,
    ) in itertools.product(
        learning_rates,
        weight_decays,
        dropouts,
        batch_sizes,
        label_smoothing,
    ):

        candidates.append(
            {
                "lr":
                    float(lr),

                "weight_decay":
                    float(wd),

                "dropout":
                    float(dropout),

                "batch_size":
                    int(batch),

                "label_smoothing":
                    float(smoothing),
            }
        )

    return candidates


def optimization_signature(cfg):
    return {
        "lr":
            float(
                cfg.get(
                    "lr",
                    1e-3,
                )
            ),

        "weight_decay":
            float(
                cfg.get(
                    "weight_decay",
                    0.0,
                )
            ),

        "dropout":
            float(
                cfg.get(
                    "dropout",
                    0.0,
                )
            ),

        "batch_size":
            int(
                cfg.get(
                    "batch_size",
                    128,
                )
            ),

        "label_smoothing":
            float(
                cfg.get(
                    "label_smoothing",
                    0.0,
                )
            ),
    }


def make_search_plan(
    capacity_plan,
):
    candidates = (
        make_common_candidates()
    )

    rng = random.Random(
        HPO_SEED
    )

    # Same 19 common candidate indices for all controls.
    selected_indices = rng.sample(
        range(
            len(
                candidates
            )
        ),
        NUM_TRIALS - 1,
    )

    common_19 = [
        candidates[i]
        for i in selected_indices
    ]

    plan = {
        "purpose":
            (
                "Reviewer capacity-control "
                "optimization audit"
            ),

        "development_benchmark_seed":
            DEV_BENCHMARK_SEED,

        "training_seed":
            TRAINING_SEED,

        "hpo_seed":
            HPO_SEED,

        "num_trials_per_control":
            NUM_TRIALS,

        "test_metrics_computed":
            False,

        "selection_metric":
            "validation filtered MRR, head+tail",

        "architecture_search":
            False,

        "capacity_fields_frozen":
            [
                "dim",
                "layers",
                "bases",
            ],

        "search_dimensions":
            {
                "lr":
                    [
                        3e-4,
                        1e-3,
                        3e-3,
                        1e-2,
                        3e-2,
                    ],

                "weight_decay":
                    [
                        0.0,
                        1e-6,
                        1e-5,
                        1e-4,
                    ],

                "dropout":
                    [
                        0.0,
                        0.1,
                        0.2,
                        0.3,
                    ],

                "batch_size":
                    [
                        32,
                        64,
                        128,
                        256,
                    ],

                "label_smoothing":
                    [
                        0.0,
                        0.05,
                        0.1,
                    ],
            },

        "controls":
            {},
    }

    for control_name in CONTROLS:

        control = (
            capacity_plan[
                "controls"
            ][
                control_name
            ]
        )

        base_cfg = dict(
            control[
                "config"
            ]
        )

        # Trial 0 = finalized optimization configuration
        # of the corresponding original baseline.
        trial0 = (
            optimization_signature(
                base_cfg
            )
        )

        trial_configs = [
            trial0
        ]

        for item in common_19:

            if (
                item
                not in trial_configs
            ):
                trial_configs.append(
                    dict(
                        item
                    )
                )

            if (
                len(
                    trial_configs
                )
                == NUM_TRIALS
            ):
                break

        if (
            len(
                trial_configs
            )
            != NUM_TRIALS
        ):
            raise RuntimeError(
                f"{control_name}: "
                "failed to build 20 trials"
            )

        plan[
            "controls"
        ][
            control_name
        ] = {
            "base_model":
                control[
                    "base_model"
                ],

            "target":
                control[
                    "target"
                ],

            "parameter_count":
                int(
                    control[
                        "parameter_count"
                    ]
                ),

            "frozen_architecture":
                {
                    "dim":
                        base_cfg.get(
                            "dim"
                        ),

                    "layers":
                        base_cfg.get(
                            "layers",
                            2,
                        ),

                    "bases":
                        base_cfg.get(
                            "bases"
                        ),
                },

            "base_config":
                base_cfg,

            "trial_optimization_configs":
                trial_configs,
        }

    return plan


def merge_config(
    base_cfg,
    optimization_cfg,
):
    cfg = dict(
        base_cfg
    )

    for key, value in (
        optimization_cfg.items()
    ):
        cfg[
            key
        ] = value

    return cfg


def validate_frozen_capacity(
    cfg,
    frozen,
):
    if (
        int(
            cfg[
                "dim"
            ]
        )
        !=
        int(
            frozen[
                "dim"
            ]
        )
    ):
        raise RuntimeError(
            "dim changed during HPO"
        )

    if (
        int(
            cfg.get(
                "layers",
                2,
            )
        )
        !=
        int(
            frozen[
                "layers"
            ]
        )
    ):
        raise RuntimeError(
            "layers changed during HPO"
        )

    expected_bases = (
        frozen.get(
            "bases"
        )
    )

    actual_bases = (
        cfg.get(
            "bases"
        )
    )

    if (
        expected_bases
        != actual_bases
    ):
        raise RuntimeError(
            "bases changed during HPO"
        )


def main():

    parser = (
        argparse.ArgumentParser()
    )

    parser.add_argument(
        "--capacity-plan",
        default=(
            "results/"
            "capacity_matched_controls/"
            "capacity_control_plan.json"
        ),
    )

    parser.add_argument(
        "--data-root",
        default=(
            ""
            "data"
        ),
    )

    parser.add_argument(
        "--out",
        default=(
            "results/"
            "capacity_matched_controls/"
            "hpo"
        ),
    )

    args = (
        parser.parse_args()
    )

    root = (
        Path.cwd()
        .resolve()
    )

    sys.path.insert(
        0,
        str(
            root
            / "src"
        ),
    )

    from kgdata import (
        load_kg,
    )

    from models import (
        build_model,
    )

    from engine import (
        train_model,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    device = torch.device(
        "cuda:0"
    )

    capacity_plan_path = (
        root
        / args.capacity_plan
    ).resolve()

    out_root = (
        root
        / args.out
    ).resolve()

    data_root = (
        Path(
            args.data_root
        )
        .resolve()
    )

    data_path = (
        data_root
        / (
            f"seed_"
            f"{DEV_BENCHMARK_SEED}"
        )
    )

    if not data_path.exists():
        raise FileNotFoundError(
            data_path
        )

    capacity_plan = (
        load_json(
            capacity_plan_path
        )
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    search_plan_path = (
        out_root
        / "search_plan.json"
    )

    if (
        search_plan_path
        .exists()
    ):

        search_plan = (
            load_json(
                search_plan_path
            )
        )

    else:

        search_plan = (
            make_search_plan(
                capacity_plan
            )
        )

        save_json(
            search_plan_path,
            search_plan,
        )

    if (
        search_plan[
            "num_trials_per_control"
        ]
        != 20
    ):
        raise RuntimeError(
            "Search-plan trial count "
            "is not 20."
        )

    if (
        search_plan[
            "test_metrics_computed"
        ]
        is not False
    ):
        raise RuntimeError(
            "Search plan must not "
            "compute test metrics."
        )

    data = load_kg(
        data_path
    )

    if (
        data.num_entities
        != 1923
        or
        data.num_relations
        != 23
        or
        len(
            data.train
        )
        != 10059
        or
        len(
            data.valid
        )
        != 1257
    ):
        raise RuntimeError(
            "Development benchmark "
            "preflight failed."
        )

    print(
        "=" * 78
    )

    print(
        "CAPACITY-MATCHED CONTROLS "
        "20-TRIAL HPO"
    )

    print(
        "=" * 78
    )

    print(
        "gpu=",
        torch.cuda
        .get_device_name(0),
    )

    print(
        "development_benchmark_seed=",
        DEV_BENCHMARK_SEED,
    )

    print(
        "training_seed=",
        TRAINING_SEED,
    )

    print(
        "trials_per_control=",
        NUM_TRIALS,
    )

    print(
        "test_metrics_computed=False"
    )

    selected = {
        "purpose":
            (
                "Reviewer capacity-control "
                "HPO selections"
            ),

        "development_benchmark_seed":
            DEV_BENCHMARK_SEED,

        "training_seed":
            TRAINING_SEED,

        "num_trials_per_control":
            NUM_TRIALS,

        "test_scored":
            False,

        "controls":
            {},
    }

    for control_name in CONTROLS:

        spec = (
            search_plan[
                "controls"
            ][
                control_name
            ]
        )

        base_model = (
            spec[
                "base_model"
            ]
        )

        base_cfg = dict(
            spec[
                "base_config"
            ]
        )

        frozen = (
            spec[
                "frozen_architecture"
            ]
        )

        expected_params = int(
            spec[
                "parameter_count"
            ]
        )

        print()

        print(
            "=" * 78
        )

        print(
            control_name
        )

        print(
            "=" * 78
        )

        control_dir = (
            out_root
            / control_name
        )

        control_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        trial_results = []

        for trial_id, opt_cfg in enumerate(
            spec[
                "trial_optimization_configs"
            ]
        ):

            trial_dir = (
                control_dir
                / f"trial_{trial_id:02d}"
            )

            trial_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            result_path = (
                trial_dir
                / "result.json"
            )

            if result_path.exists():

                previous = (
                    load_json(
                        result_path
                    )
                )

                if (
                    previous.get(
                        "status"
                    )
                    == "PASS"
                ):

                    trial_results.append(
                        previous
                    )

                    print(
                        f"[skip] "
                        f"trial={trial_id:02d} "
                        f"val_MRR="
                        f"{previous['best_val_mrr']:.6f}",
                        flush=True,
                    )

                    continue

            cfg = (
                merge_config(
                    base_cfg,
                    opt_cfg,
                )
            )

            validate_frozen_capacity(
                cfg,
                frozen,
            )

            set_seed(
                TRAINING_SEED
            )

            model = build_model(
                base_model,
                data.num_entities,
                data.num_relations,
                cfg,
                pretrained=None,
            ).to(
                device
            )

            actual_params = int(
                model.parameter_count()
            )

            if (
                actual_params
                != expected_params
            ):
                raise RuntimeError(
                    f"{control_name} "
                    f"trial {trial_id}: "
                    f"parameter count changed "
                    f"{actual_params} != "
                    f"{expected_params}"
                )

            torch.cuda.empty_cache()

            torch.cuda.reset_peak_memory_stats(
                device
            )

            torch.cuda.synchronize(
                device
            )

            start = (
                time.perf_counter()
            )

            training = train_model(
                model,
                data,
                cfg,
                TRAINING_SEED,
            )

            torch.cuda.synchronize(
                device
            )

            seconds = (
                time.perf_counter()
                - start
            )

            peak_gpu_gb = float(
                torch.cuda
                .max_memory_allocated(
                    device
                )
                / 1024**3
            )

            best_epoch = (
                training[
                    "best_epoch"
                ]
            )

            max_epochs = int(
                cfg.get(
                    "max_epochs",
                    300,
                )
            )

            eval_every = int(
                cfg.get(
                    "eval_every",
                    5,
                )
            )

            boundary = bool(
                best_epoch is not None
                and
                best_epoch
                >=
                max_epochs
                -
                eval_every
            )

            result = {
                "status":
                    "PASS",

                "control":
                    control_name,

                "base_model":
                    base_model,

                "trial_id":
                    trial_id,

                "parameters":
                    actual_params,

                "config":
                    cfg,

                "optimization_config":
                    opt_cfg,

                "best_val_mrr":
                    float(
                        training[
                            "best_val_mrr"
                        ]
                    ),

                "best_epoch":
                    best_epoch,

                "max_epochs":
                    max_epochs,

                "at_epoch_boundary":
                    boundary,

                "seconds":
                    seconds,

                "peak_gpu_gb":
                    peak_gpu_gb,

                "test_scored":
                    False,
            }

            save_json(
                result_path,
                result,
            )

            save_json(
                trial_dir
                / "training_history.json",

                training[
                    "history"
                ],
            )

            trial_results.append(
                result
            )

            print(
                f"trial={trial_id:02d} "
                f"val_MRR="
                f"{result['best_val_mrr']:.6f} "
                f"epoch="
                f"{best_epoch} "
                f"boundary="
                f"{boundary} "
                f"peak="
                f"{peak_gpu_gb:.3f}GB "
                f"cfg="
                f"{json.dumps(opt_cfg, sort_keys=True)}",
                flush=True,
            )

            del model

            torch.cuda.empty_cache()

        if (
            len(
                trial_results
            )
            != NUM_TRIALS
        ):
            raise RuntimeError(
                f"{control_name}: "
                "HPO incomplete."
            )

        ordered = sorted(
            trial_results,

            key=lambda x:
                (
                    -float(
                        x[
                            "best_val_mrr"
                        ]
                    ),
                    int(
                        x[
                            "trial_id"
                        ]
                    ),
                ),
        )

        best = ordered[0]

        selected[
            "controls"
        ][
            control_name
        ] = {
            "base_model":
                base_model,

            "target":
                spec[
                    "target"
                ],

            "parameters":
                expected_params,

            "selected_trial":
                int(
                    best[
                        "trial_id"
                    ]
                ),

            "best_val_mrr":
                float(
                    best[
                        "best_val_mrr"
                    ]
                ),

            "best_epoch":
                best[
                    "best_epoch"
                ],

            "needs_convergence_extension":
                bool(
                    best[
                        "at_epoch_boundary"
                    ]
                ),

            "best_config":
                best[
                    "config"
                ],

            "test_scored":
                False,
        }

        print()

        print(
            "Top 5 trials:"
        )

        for row in ordered[:5]:

            print(
                f"trial="
                f"{row['trial_id']:02d} "
                f"val_MRR="
                f"{row['best_val_mrr']:.6f} "
                f"epoch="
                f"{row['best_epoch']} "
                f"cfg="
                f"{json.dumps(row['optimization_config'], sort_keys=True)}"
            )

        print()

        print(
            "SELECTED:"
        )

        print(
            json.dumps(
                selected[
                    "controls"
                ][
                    control_name
                ],
                indent=2,
            )
        )

    save_json(
        out_root
        / "selected_controls.json",

        selected,
    )

    print()

    print(
        "=" * 78
    )

    print(
        "CAPACITY-CONTROL HPO SUMMARY"
    )

    print(
        "=" * 78
    )

    any_boundary = False

    for control_name in CONTROLS:

        item = (
            selected[
                "controls"
            ][
                control_name
            ]
        )

        any_boundary = (
            any_boundary
            or
            item[
                "needs_convergence_extension"
            ]
        )

        print(
            f"{control_name:<15s} "
            f"trial="
            f"{item['selected_trial']:02d} "
            f"val_MRR="
            f"{item['best_val_mrr']:.6f} "
            f"epoch="
            f"{item['best_epoch']} "
            f"boundary="
            f"{item['needs_convergence_extension']}"
        )

    print()

    print(
        "No test metric was computed "
        "during HPO."
    )

    if any_boundary:

        print(
            "[CHECK] At least one selected "
            "configuration requires "
            "convergence extension."
        )

    else:

        print(
            "[PASS] No selected configuration "
            "is at the epoch boundary."
        )

    print()

    print(
        "[PASS] CAPACITY-MATCHED "
        "CONTROL HPO COMPLETED"
    )


if __name__ == "__main__":
    main()
