from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils import data as torch_data


MODEL_ARCHITECTURE = {
    "input_dim": 32,
    "hidden_dims": [32, 32, 32, 32, 32, 32],
    "message_func": "distmult",
    "aggregate_func": "pna",
    "short_cut": True,
    "layer_norm": True,
    "dependent": True,
    "remove_one_hop": True,
}

SEARCH_SPACE = {
    "lr": [
        1.0e-3,
        3.0e-3,
        5.0e-3,
    ],

    "batch_size": [
        32,
        64,
    ],

    "num_negative": [
        16,
        32,
        64,
    ],

    "adversarial_temperature": [
        0.0,
        0.5,
        1.0,
    ],

    "weight_decay": [
        0.0,
        1.0e-5,
        1.0e-4,
    ],
}

OFFICIAL_REFERENCE_CONFIG = {
    "lr": 5.0e-3,
    "batch_size": 64,
    "num_negative": 32,
    "adversarial_temperature": 0.5,
    "weight_decay": 0.0,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def install_torch_scatter_shim(
    project_root: Path,
) -> None:

    sys.path.insert(
        0,
        str(
            project_root
            / "src"
        ),
    )

    from nbfnet_native_scatter import (
        scatter,
        scatter_add,
    )

    shim = types.ModuleType(
        "torch_scatter"
    )

    shim.scatter = scatter
    shim.scatter_add = scatter_add

    shim.__version__ = (
        "native-pytorch-shim"
    )

    sys.modules[
        "torch_scatter"
    ] = shim


def patch_standard_pyg_propagation(
    layers_module,
) -> None:

    from torch_geometric.nn.conv import (
        MessagePassing,
    )

    def standard_pyg_propagate(
        self,
        edge_index,
        size=None,
        **kwargs,
    ):
        return MessagePassing.propagate(
            self,
            edge_index,
            size=size,
            **kwargs,
        )

    (
        layers_module
        .GeneralizedRelationalConv
        .propagate
    ) = standard_pyg_propagate


def build_model(
    models,
    num_relation: int,
):
    return models.NBFNet(
        input_dim=(
            MODEL_ARCHITECTURE[
                "input_dim"
            ]
        ),

        hidden_dims=list(
            MODEL_ARCHITECTURE[
                "hidden_dims"
            ]
        ),

        num_relation=num_relation,

        message_func=(
            MODEL_ARCHITECTURE[
                "message_func"
            ]
        ),

        aggregate_func=(
            MODEL_ARCHITECTURE[
                "aggregate_func"
            ]
        ),

        short_cut=(
            MODEL_ARCHITECTURE[
                "short_cut"
            ]
        ),

        layer_norm=(
            MODEL_ARCHITECTURE[
                "layer_norm"
            ]
        ),

        dependent=(
            MODEL_ARCHITECTURE[
                "dependent"
            ]
        ),

        remove_one_hop=(
            MODEL_ARCHITECTURE[
                "remove_one_hop"
            ]
        ),
    )


def strict_compute_ranking(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:

    pos_pred = pred.gather(
        -1,
        target.unsqueeze(-1),
    )

    return (
        torch.sum(
            (
                pos_pred
                < pred
            )
            & mask,
            dim=-1,
        )
        + 1
    )


@torch.no_grad()
def evaluate_validation(
    model,
    tasks,
    valid_data,
    filtered_data,
    batch_size: int,
):

    device = next(
        model.parameters()
    ).device

    triplets = torch.cat(
        [
            valid_data
            .target_edge_index,

            valid_data
            .target_edge_type
            .unsqueeze(0),
        ],
        dim=0,
    ).t().detach().cpu()

    loader = torch_data.DataLoader(
        triplets,
        batch_size=batch_size,
        shuffle=False,
    )

    ranks = []

    model.eval()

    for batch in loader:

        batch = batch.to(
            device
        )

        tail_batch, head_batch = (
            tasks.all_negative(
                valid_data,
                batch,
            )
        )

        tail_pred = model(
            valid_data,
            tail_batch,
        )

        head_pred = model(
            valid_data,
            head_batch,
        )

        tail_mask, head_mask = (
            tasks.strict_negative_mask(
                filtered_data,
                batch,
            )
        )

        (
            positive_head,
            positive_tail,
            _,
        ) = batch.t()

        tail_rank = (
            strict_compute_ranking(
                tail_pred,
                positive_tail,
                tail_mask,
            )
        )

        head_rank = (
            strict_compute_ranking(
                head_pred,
                positive_head,
                head_mask,
            )
        )

        ranks.append(
            tail_rank
            .detach()
            .cpu()
        )

        ranks.append(
            head_rank
            .detach()
            .cpu()
        )

    ranking = torch.cat(
        ranks
    ).float()

    return {
        "MRR": float(
            (
                1.0
                / ranking
            ).mean()
        ),

        "H@1": float(
            (
                ranking <= 1
            )
            .float()
            .mean()
        ),

        "H@3": float(
            (
                ranking <= 3
            )
            .float()
            .mean()
        ),

        "H@10": float(
            (
                ranking <= 10
            )
            .float()
            .mean()
        ),

        "MeanRank": float(
            ranking.mean()
        ),

        "rank_queries": int(
            ranking.numel()
        ),
    }


def generate_search_plan(
    num_trials: int,
    hpo_seed: int,
):

    keys = list(
        SEARCH_SPACE.keys()
    )

    values = [
        SEARCH_SPACE[key]
        for key in keys
    ]

    all_configs = []

    for combination in itertools.product(
        *values
    ):

        config = {
            key: value
            for key, value
            in zip(
                keys,
                combination,
            )
        }

        all_configs.append(
            config
        )

    reference = dict(
        OFFICIAL_REFERENCE_CONFIG
    )

    remaining = [
        config
        for config in all_configs
        if config != reference
    ]

    rng = random.Random(
        hpo_seed
    )

    selected = rng.sample(
        remaining,
        num_trials - 1,
    )

    plan = [
        reference
    ] + selected

    return [
        {
            "trial_id":
                index,

            "config":
                config,

            "reference_config":
                (
                    index == 0
                ),
        }

        for index, config
        in enumerate(plan)
    ]


def save_json(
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


def write_history(
    path: Path,
    history,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_mrr",
                "val_h1",
                "val_h3",
                "val_h10",
                "val_mean_rank",
                "improved",
            ],
        )

        writer.writeheader()

        for row in history:
            writer.writerow(
                row
            )


def train_trial(
    *,
    models,
    tasks,
    bundle,
    config,
    training_seed: int,
    max_epochs: int,
    eval_every: int,
    patience: int,
    eval_batch_size: int,
    device,
):

    set_seed(
        training_seed
    )

    model = build_model(
        models,
        bundle.num_model_relations,
    ).to(
        device
    )

    train_data = (
        bundle
        .train_data
        .to(device)
    )

    valid_data = (
        bundle
        .valid_data
        .to(device)
    )

    filtered_data = (
        bundle
        .filtered_data
        .to(device)
    )

    train_triplets = (
        torch.cat(
            [
                train_data
                .target_edge_index,

                train_data
                .target_edge_type
                .unsqueeze(0),
            ],
            dim=0,
        )
        .t()
        .detach()
        .cpu()
    )

    optimizer = torch.optim.Adam(
        model.parameters(),

        lr=float(
            config["lr"]
        ),

        weight_decay=float(
            config[
                "weight_decay"
            ]
        ),
    )

    best_val = float(
        "-inf"
    )

    best_epoch = None
    best_state = None

    bad_checks = 0
    history = []

    stopped_early = False

    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats(
        device
    )

    torch.cuda.synchronize(
        device
    )

    start_time = (
        time.perf_counter()
    )

    for epoch in range(
        1,
        max_epochs + 1,
    ):

        model.train()

        epoch_generator = (
            torch.Generator()
            .manual_seed(
                training_seed
                + epoch
            )
        )

        loader = torch_data.DataLoader(
            train_triplets,

            batch_size=int(
                config[
                    "batch_size"
                ]
            ),

            shuffle=True,

            generator=(
                epoch_generator
            ),
        )

        total_loss = 0.0
        total_count = 0

        for batch in loader:

            batch = batch.to(
                device
            )

            sampled = (
                tasks
                .negative_sampling(
                    train_data,

                    batch,

                    num_negative=int(
                        config[
                            "num_negative"
                        ]
                    ),

                    strict=True,
                )
            )

            pred = model(
                train_data,
                sampled,
            )

            target = (
                torch.zeros_like(
                    pred
                )
            )

            target[
                :,
                0
            ] = 1.0

            element_loss = (
                F
                .binary_cross_entropy_with_logits(
                    pred,
                    target,
                    reduction="none",
                )
            )

            neg_weight = (
                torch.ones_like(
                    pred
                )
            )

            temperature = float(
                config[
                    "adversarial_temperature"
                ]
            )

            num_negative = int(
                config[
                    "num_negative"
                ]
            )

            with torch.no_grad():

                if temperature > 0:

                    neg_weight[
                        :,
                        1:
                    ] = F.softmax(
                        pred[
                            :,
                            1:
                        ]
                        / temperature,

                        dim=-1,
                    )

                else:

                    neg_weight[
                        :,
                        1:
                    ] = (
                        1.0
                        / num_negative
                    )

            loss = (
                (
                    element_loss
                    * neg_weight
                )
                .sum(dim=-1)
                / neg_weight
                .sum(dim=-1)
            ).mean()

            if not torch.isfinite(
                loss
            ):
                raise RuntimeError(
                    "Non-finite training loss"
                )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            optimizer.step()

            batch_count = int(
                batch.shape[0]
            )

            total_loss += (
                float(
                    loss
                    .detach()
                    .cpu()
                )
                * batch_count
            )

            total_count += (
                batch_count
            )

        epoch_loss = (
            total_loss
            / max(
                total_count,
                1,
            )
        )

        if (
            epoch % eval_every
            != 0
            and epoch
            != max_epochs
        ):
            continue

        val = evaluate_validation(
            model,
            tasks,
            valid_data,
            filtered_data,
            eval_batch_size,
        )

        improved = (
            val["MRR"]
            > best_val
            + 1.0e-8
        )

        if improved:

            best_val = (
                val["MRR"]
            )

            best_epoch = epoch

            best_state = {
                key:
                    value
                    .detach()
                    .cpu()
                    .clone()

                for key, value
                in model
                .state_dict()
                .items()
            }

            bad_checks = 0

        else:

            bad_checks += 1

        history.append(
            {
                "epoch":
                    epoch,

                "train_loss":
                    epoch_loss,

                "val_mrr":
                    val["MRR"],

                "val_h1":
                    val["H@1"],

                "val_h3":
                    val["H@3"],

                "val_h10":
                    val["H@10"],

                "val_mean_rank":
                    val["MeanRank"],

                "improved":
                    bool(
                        improved
                    ),
            }
        )

        print(
            f"    epoch={epoch:03d} "
            f"loss={epoch_loss:.6f} "
            f"val_MRR="
            f"{val['MRR']:.6f} "
            f"{'*' if improved else ''}",
            flush=True,
        )

        if bad_checks >= patience:

            stopped_early = True

            break

    torch.cuda.synchronize(
        device
    )

    seconds = (
        time.perf_counter()
        - start_time
    )

    if best_state is None:
        raise RuntimeError(
            "No validation checkpoint "
            "was selected"
        )

    model.load_state_dict(
        best_state
    )

    parameters = int(
        sum(
            p.numel()
            for p in model.parameters()
        )
    )

    peak_gpu_gb = float(
        torch.cuda
        .max_memory_allocated(
            device
        )
        / 1024**3
    )

    last_epoch = (
        history[-1]["epoch"]
        if history
        else 0
    )

    needs_extension = bool(
        best_epoch
        >= max_epochs
        - eval_every
    )

    result = {
        "best_val_mrr":
            best_val,

        "best_epoch":
            best_epoch,

        "last_epoch":
            last_epoch,

        "stopped_early":
            stopped_early,

        "needs_convergence_extension":
            needs_extension,

        "seconds":
            seconds,

        "peak_gpu_gb":
            peak_gpu_gb,

        "parameters":
            parameters,

        "validation_queries":
            (
                2
                * 1257
            ),

        "test_scored":
            False,
    }

    return (
        model,
        best_state,
        history,
        result,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repo",
        default=(
            "third_party/"
            "NBFNet-PyG"
        ),
    )

    parser.add_argument(
        "--data",
        default=(
            "../"
            ""
            "data/seed_701"
        ),
    )

    parser.add_argument(
        "--out",
        default=(
            "results/"
            "nbfnet_hpo"
        ),
    )

    parser.add_argument(
        "--training-seed",
        type=int,
        default=31027,
    )

    parser.add_argument(
        "--hpo-seed",
        type=int,
        default=20261118,
    )

    parser.add_argument(
        "--num-trials",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=40,
    )

    parser.add_argument(
        "--eval-every",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    project_root = (
        Path.cwd()
        .resolve()
    )

    repo = (
        project_root
        / args.repo
    ).resolve()

    data_root = Path(
        args.data
    ).resolve()

    out_root = (
        project_root
        / args.out
    ).resolve()

    if not repo.exists():
        raise FileNotFoundError(
            repo
        )

    if not data_root.exists():
        raise FileNotFoundError(
            data_root
        )

    if args.num_trials != 20:
        raise RuntimeError(
            "The predeclared protocol "
            "requires exactly 20 trials."
        )

    sys.path.insert(
        0,
        str(repo),
    )

    sys.path.insert(
        0,
        str(
            project_root
            / "src"
        ),
    )

    install_torch_scatter_shim(
        project_root
    )

    from nbfnet import (
        layers,
        models,
        tasks,
    )

    patch_standard_pyg_propagation(
        layers
    )

    from nbfnet_bkg_adapter import (
        load_bkg_for_nbfnet,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    device = torch.device(
        "cuda:0"
    )

    bundle = (
        load_bkg_for_nbfnet(
            data_root
        )
    )

    if (
        len(
            bundle.id_to_entity
        )
        != 1923
    ):
        raise RuntimeError(
            "Entity-count preflight failed"
        )

    if (
        bundle
        .num_base_relations
        != 23
    ):
        raise RuntimeError(
            "Relation-count preflight failed"
        )

    if (
        bundle
        .train_data
        .target_edge_index
        .shape[1]
        != 10059
    ):
        raise RuntimeError(
            "Train-count preflight failed"
        )

    if (
        bundle
        .valid_data
        .target_edge_index
        .shape[1]
        != 1257
    ):
        raise RuntimeError(
            "Validation-count preflight failed"
        )

    if (
        bundle
        .test_data
        .target_edge_index
        .shape[1]
        != 1257
    ):
        raise RuntimeError(
            "Test-count preflight failed"
        )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    plan_file = (
        out_root
        / "search_plan.json"
    )

    protocol = {
        "model":
            "NBFNet",

        "purpose":
            (
                "M6 path-based "
                "comparator HPO"
            ),

        "development_benchmark_seed":
            701,

        "training_seed":
            args.training_seed,

        "hpo_seed":
            args.hpo_seed,

        "num_trials":
            args.num_trials,

        "selection_metric":
            (
                "validation filtered MRR, "
                "head+tail"
            ),

        "ranking_rule":
            (
                "1 + count("
                "candidate_score > "
                "gold_score)"
            ),

        "test_metrics_computed":
            False,

        "test_triples_used_only_for":
            (
                "filtered-ranking "
                "known-true mask"
            ),

        "architecture":
            MODEL_ARCHITECTURE,

        "search_space":
            SEARCH_SPACE,

        "max_epochs":
            args.max_epochs,

        "eval_every":
            args.eval_every,

        "patience":
            args.patience,

        "eval_batch_size":
            args.eval_batch_size,

        "optimizer":
            "Adam",

        "negative_sampling":
            "strict",

        "scatter_backend":
            "native PyTorch",

        "propagation_backend":
            "standard PyG",
    }

    if plan_file.exists():

        stored_plan = json.loads(
            plan_file.read_text(
                encoding="utf-8"
            )
        )

        plan = stored_plan[
            "trials"
        ]

        if (
            stored_plan[
                "protocol"
            ]
            != protocol
        ):
            raise RuntimeError(
                "Existing search plan does "
                "not match the frozen "
                "HPO protocol."
            )

        print(
            "[resume] Existing frozen "
            "search plan loaded.",
            flush=True,
        )

    else:

        plan = generate_search_plan(
            args.num_trials,
            args.hpo_seed,
        )

        save_json(
            plan_file,

            {
                "protocol":
                    protocol,

                "trials":
                    plan,
            },
        )

        print(
            "[PASS] Frozen search plan "
            "created.",
            flush=True,
        )

    print()
    print(
        "=" * 78
    )
    print(
        "NBFNET HPO"
    )
    print(
        "=" * 78
    )

    print(
        "device=",
        device,
    )

    print(
        "gpu=",
        torch.cuda
        .get_device_name(0),
    )

    print(
        "development benchmark="
        "seed_701"
    )

    print(
        "training seed=",
        args.training_seed,
    )

    print(
        "trials=",
        len(plan),
    )

    print(
        "test scoring=DISABLED"
    )

    print()

    summaries = []

    for trial in plan:

        trial_id = int(
            trial[
                "trial_id"
            ]
        )

        config = dict(
            trial[
                "config"
            ]
        )

        trial_dir = (
            out_root
            / (
                f"trial_"
                f"{trial_id:02d}"
            )
        )

        result_file = (
            trial_dir
            / "result.json"
        )

        checkpoint_file = (
            trial_dir
            / "checkpoint.pt"
        )

        if result_file.exists():

            previous = json.loads(
                result_file.read_text(
                    encoding="utf-8"
                )
            )

            if (
                previous.get(
                    "status"
                )
                == "PASS"
            ):
                print(
                    f"[skip] trial "
                    f"{trial_id:02d} "
                    f"already complete",
                    flush=True,
                )

                summaries.append(
                    previous
                )

                continue

        trial_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        print()
        print(
            "-" * 78
        )

        print(
            f"TRIAL "
            f"{trial_id:02d}"
        )

        print(
            json.dumps(
                config,
                sort_keys=True,
            )
        )

        print(
            "-" * 78
        )

        try:

            (
                model,
                best_state,
                history,
                training_result,
            ) = train_trial(
                models=models,
                tasks=tasks,
                bundle=bundle,
                config=config,
                training_seed=(
                    args
                    .training_seed
                ),
                max_epochs=(
                    args
                    .max_epochs
                ),
                eval_every=(
                    args
                    .eval_every
                ),
                patience=(
                    args
                    .patience
                ),
                eval_batch_size=(
                    args
                    .eval_batch_size
                ),
                device=device,
            )

            result = {
                "status":
                    "PASS",

                "trial_id":
                    trial_id,

                "reference_config":
                    bool(
                        trial[
                            "reference_config"
                        ]
                    ),

                "config":
                    config,

                "training":
                    training_result,

                "test_scored":
                    False,
            }

            write_history(
                trial_dir
                / "history.csv",

                history,
            )

            torch.save(
                {
                    "state_dict":
                        best_state,

                    "config":
                        config,

                    "architecture":
                        MODEL_ARCHITECTURE,

                    "training":
                        training_result,

                    "test_scored":
                        False,
                },

                checkpoint_file,
            )

            save_json(
                result_file,
                result,
            )

            summaries.append(
                result
            )

            print(
                f"[PASS] trial "
                f"{trial_id:02d}: "
                f"best_val_MRR="
                f"{training_result['best_val_mrr']:.6f} "
                f"epoch="
                f"{training_result['best_epoch']} "
                f"time="
                f"{training_result['seconds']:.1f}s "
                f"peak="
                f"{training_result['peak_gpu_gb']:.2f}GB",
                flush=True,
            )

            del model

            torch.cuda.empty_cache()

        except Exception as exc:

            failure = {
                "status":
                    "FAIL",

                "trial_id":
                    trial_id,

                "config":
                    config,

                "error_type":
                    type(
                        exc
                    ).__name__,

                "error":
                    str(exc),

                "test_scored":
                    False,
            }

            save_json(
                result_file,
                failure,
            )

            torch.cuda.empty_cache()

            raise

    if len(summaries) != 20:
        raise RuntimeError(
            f"Expected 20 PASS trials, "
            f"got {len(summaries)}"
        )

    if any(
        item[
            "status"
        ]
        != "PASS"
        for item in summaries
    ):
        raise RuntimeError(
            "At least one HPO trial failed."
        )

    summaries = sorted(
        summaries,
        key=lambda item:
        int(
            item[
                "trial_id"
            ]
        ),
    )

    summary_csv = (
        out_root
        / "hpo_summary.csv"
    )

    with summary_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        fields = [
            "trial_id",
            "reference_config",
            "lr",
            "batch_size",
            "num_negative",
            "adversarial_temperature",
            "weight_decay",
            "best_val_mrr",
            "best_epoch",
            "last_epoch",
            "stopped_early",
            "needs_convergence_extension",
            "seconds",
            "peak_gpu_gb",
            "parameters",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for item in summaries:

            cfg = item[
                "config"
            ]

            trn = item[
                "training"
            ]

            writer.writerow(
                {
                    "trial_id":
                        item[
                            "trial_id"
                        ],

                    "reference_config":
                        item[
                            "reference_config"
                        ],

                    "lr":
                        cfg["lr"],

                    "batch_size":
                        cfg[
                            "batch_size"
                        ],

                    "num_negative":
                        cfg[
                            "num_negative"
                        ],

                    "adversarial_temperature":
                        cfg[
                            "adversarial_temperature"
                        ],

                    "weight_decay":
                        cfg[
                            "weight_decay"
                        ],

                    "best_val_mrr":
                        trn[
                            "best_val_mrr"
                        ],

                    "best_epoch":
                        trn[
                            "best_epoch"
                        ],

                    "last_epoch":
                        trn[
                            "last_epoch"
                        ],

                    "stopped_early":
                        trn[
                            "stopped_early"
                        ],

                    "needs_convergence_extension":
                        trn[
                            "needs_convergence_extension"
                        ],

                    "seconds":
                        trn[
                            "seconds"
                        ],

                    "peak_gpu_gb":
                        trn[
                            "peak_gpu_gb"
                        ],

                    "parameters":
                        trn[
                            "parameters"
                        ],
                }
            )

    best = max(
        summaries,

        key=lambda item:
        (
            item[
                "training"
            ][
                "best_val_mrr"
            ],

            -int(
                item[
                    "trial_id"
                ]
            ),
        ),
    )

    selected = {
        "model":
            "NBFNet",

        "trial_id":
            best[
                "trial_id"
            ],

        "best_config":
            best[
                "config"
            ],

        "best_val_mrr":
            best[
                "training"
            ][
                "best_val_mrr"
            ],

        "best_epoch":
            best[
                "training"
            ][
                "best_epoch"
            ],

        "needs_convergence_extension":
            best[
                "training"
            ][
                "needs_convergence_extension"
            ],

        "architecture":
            MODEL_ARCHITECTURE,

        "protocol":
            protocol,

        "test_scored":
            False,
    }

    save_json(
        out_root
        / "selected_config.json",

        selected,
    )

    ranked = sorted(
        summaries,

        key=lambda item:
        (
            -item[
                "training"
            ][
                "best_val_mrr"
            ],

            int(
                item[
                    "trial_id"
                ]
            ),
        ),
    )

    print()
    print(
        "=" * 78
    )

    print(
        "NBFNET HPO COMPLETE"
    )

    print(
        "=" * 78
    )

    print()

    print(
        "Top 5 trials:"
    )

    for item in ranked[:5]:

        print(
            f"trial="
            f"{item['trial_id']:02d} "
            f"val_MRR="
            f"{item['training']['best_val_mrr']:.6f} "
            f"epoch="
            f"{item['training']['best_epoch']} "
            f"cfg="
            f"{json.dumps(item['config'], sort_keys=True)}"
        )

    print()

    print(
        "SELECTED:"
    )

    print(
        json.dumps(
            selected,
            indent=2,
        )
    )

    print()

    if selected[
        "needs_convergence_extension"
    ]:

        print(
            "[IMPORTANT] Selected trial "
            "reached the HPO epoch boundary."
        )

        print(
            "Run a convergence-extension "
            "audit before the paired main runs."
        )

    else:

        print(
            "[PASS] Selected trial is not "
            "at the HPO epoch boundary."
        )

    print()

    print(
        "No test metric was computed "
        "during HPO."
    )


if __name__ == "__main__":
    main()
