from __future__ import annotations

import argparse
import csv
import inspect
import json
import random
import statistics
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils import data as torch_data


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2),
        encoding="utf-8",
    )


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------
# Windows / RTX5090 compatibility
# ----------------------------------------------------------------------

def install_torch_scatter_shim(project_root: Path):
    sys.path.insert(
        0,
        str(project_root / "src"),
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
    shim.__version__ = "native-pytorch-shim"

    sys.modules[
        "torch_scatter"
    ] = shim


def patch_standard_pyg_propagation(
    layers_module,
):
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


# ----------------------------------------------------------------------
# Source-interface preflight
# ----------------------------------------------------------------------

def require_parameters(
    fn,
    required,
    label,
):
    sig = inspect.signature(fn)

    actual = set(
        sig.parameters.keys()
    )

    missing = [
        x for x in required
        if x not in actual
    ]

    if missing:
        raise RuntimeError(
            f"{label} interface mismatch. "
            f"missing={missing}, "
            f"actual={sig}"
        )

    print(
        f"[PASS] {label}: {sig}",
        flush=True,
    )


def interface_preflight(
    models,
    tasks,
):
    require_parameters(
        models.NBFNet.__init__,
        [
            "input_dim",
            "hidden_dims",
            "num_relation",
            "message_func",
            "aggregate_func",
            "short_cut",
            "layer_norm",
            "dependent",
            "remove_one_hop",
        ],
        "models.NBFNet.__init__",
    )

    require_parameters(
        tasks.negative_sampling,
        [
            "data",
            "batch",
            "num_negative",
            "strict",
        ],
        "tasks.negative_sampling",
    )

    require_parameters(
        tasks.all_negative,
        [
            "data",
            "batch",
        ],
        "tasks.all_negative",
    )

    require_parameters(
        tasks.strict_negative_mask,
        [
            "data",
            "batch",
        ],
        "tasks.strict_negative_mask",
    )


# ----------------------------------------------------------------------
# HPO artifact
# ----------------------------------------------------------------------

def load_selected_config(path: Path):
    obj = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if obj["model"] != "NBFNet":
        raise RuntimeError(
            "Selected configuration is not NBFNet."
        )

    if obj["test_scored"] is not False:
        raise RuntimeError(
            "HPO test_scored must be false."
        )

    if obj[
        "needs_convergence_extension"
    ]:
        raise RuntimeError(
            "Convergence extension is required."
        )

    protocol = obj["protocol"]

    if (
        protocol[
            "development_benchmark_seed"
        ]
        != 701
    ):
        raise RuntimeError(
            "Unexpected HPO benchmark seed."
        )

    if (
        protocol["training_seed"]
        != 31027
    ):
        raise RuntimeError(
            "Unexpected HPO training seed."
        )

    if (
        protocol["num_trials"]
        != 20
    ):
        raise RuntimeError(
            "Expected 20 HPO trials."
        )

    return obj


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------

def build_model(
    models,
    num_relation,
    architecture,
):
    return models.NBFNet(
        input_dim=int(
            architecture[
                "input_dim"
            ]
        ),

        hidden_dims=[
            int(x)
            for x in
            architecture[
                "hidden_dims"
            ]
        ],

        num_relation=int(
            num_relation
        ),

        message_func=(
            architecture[
                "message_func"
            ]
        ),

        aggregate_func=(
            architecture[
                "aggregate_func"
            ]
        ),

        short_cut=bool(
            architecture[
                "short_cut"
            ]
        ),

        layer_norm=bool(
            architecture[
                "layer_norm"
            ]
        ),

        dependent=bool(
            architecture[
                "dependent"
            ]
        ),

        remove_one_hop=bool(
            architecture[
                "remove_one_hop"
            ]
        ),
    )


# ----------------------------------------------------------------------
# Ranking
# ----------------------------------------------------------------------

def strict_ranking(
    pred,
    target,
    mask,
):
    """
    Same rule as the CE-RGCN experiments:

        rank =
            1 + number of candidates
                whose score is strictly
                greater than the gold score.
    """

    gold = pred.gather(
        -1,
        target.unsqueeze(-1),
    )

    return (
        (
            (gold < pred)
            & mask
        )
        .sum(dim=-1)
        + 1
    )


def metrics_from_ranks(
    ranks,
):
    ranks = ranks.to(
        torch.float64
    )

    return {
        "MRR":
            float(
                (
                    1.0 / ranks
                ).mean()
            ),

        "Hits@1":
            float(
                (
                    ranks <= 1
                )
                .double()
                .mean()
            ),

        "Hits@3":
            float(
                (
                    ranks <= 3
                )
                .double()
                .mean()
            ),

        "Hits@10":
            float(
                (
                    ranks <= 10
                )
                .double()
                .mean()
            ),

        "MeanRank":
            float(
                ranks.mean()
            ),

        "RankQueries":
            int(
                ranks.numel()
            ),
    }


# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------

@torch.no_grad()
def validation_mrr(
    model,
    tasks,
    valid_data,
    filtered_data,
    batch_size,
):
    device = next(
        model.parameters()
    ).device

    triples = torch.cat(
        [
            valid_data
            .target_edge_index,

            valid_data
            .target_edge_type
            .unsqueeze(0),
        ],
        dim=0,
    ).t().cpu()

    loader = (
        torch_data.DataLoader(
            triples,
            batch_size=batch_size,
            shuffle=False,
        )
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

        head, tail, _ = (
            batch.t()
        )

        ranks.append(
            strict_ranking(
                tail_pred,
                tail,
                tail_mask,
            )
            .detach()
            .cpu()
        )

        ranks.append(
            strict_ranking(
                head_pred,
                head,
                head_mask,
            )
            .detach()
            .cpu()
        )

    ranks = torch.cat(
        ranks
    ).float()

    return float(
        (
            1.0 / ranks
        ).mean()
    )


# ----------------------------------------------------------------------
# Test evaluation
# ----------------------------------------------------------------------

@torch.no_grad()
def evaluate_test(
    model,
    tasks,
    test_data,
    filtered_data,
    families,
    relation_names,
    head_type_masks,
    tail_type_masks,
    batch_size,
    type_constrained=False,
):

    device = next(
        model.parameters()
    ).device

    triples = torch.cat(
        [
            test_data
            .target_edge_index,

            test_data
            .target_edge_type
            .unsqueeze(0),
        ],
        dim=0,
    ).t().cpu()

    if len(
        families
    ) != len(
        triples
    ):
        raise RuntimeError(
            "Test-family length mismatch."
        )

    loader = (
        torch_data.DataLoader(
            torch.arange(
                len(triples)
            ),
            batch_size=batch_size,
            shuffle=False,
        )
    )

    all_tail = []
    all_head = []
    all_index = []

    model.eval()

    for index in loader:

        batch = (
            triples[
                index
            ]
            .to(device)
        )

        tail_batch, head_batch = (
            tasks.all_negative(
                test_data,
                batch,
            )
        )

        tail_pred = model(
            test_data,
            tail_batch,
        )

        head_pred = model(
            test_data,
            head_batch,
        )

        tail_mask, head_mask = (
            tasks.strict_negative_mask(
                filtered_data,
                batch,
            )
        )

        head, tail, relation = (
            batch.t()
        )

        if type_constrained:

            typed_tail = (
                tail_type_masks[
                    relation.cpu()
                ]
                .to(device)
            )

            typed_head = (
                head_type_masks[
                    relation.cpu()
                ]
                .to(device)
            )

            tail_mask = (
                tail_mask
                & typed_tail
            )

            head_mask = (
                head_mask
                & typed_head
            )

            # Ensure gold remains rankable.
            tail_mask.scatter_(
                1,
                tail.unsqueeze(-1),
                True,
            )

            head_mask.scatter_(
                1,
                head.unsqueeze(-1),
                True,
            )

        tail_rank = strict_ranking(
            tail_pred,
            tail,
            tail_mask,
        )

        head_rank = strict_ranking(
            head_pred,
            head,
            head_mask,
        )

        all_tail.append(
            tail_rank.cpu()
        )

        all_head.append(
            head_rank.cpu()
        )

        all_index.append(
            index.cpu()
        )

    tail_rank = torch.cat(
        all_tail
    )

    head_rank = torch.cat(
        all_head
    )

    index = torch.cat(
        all_index
    )

    expected = torch.arange(
        len(triples)
    )

    if not torch.equal(
        index,
        expected,
    ):
        raise RuntimeError(
            "Evaluation ordering changed."
        )

    overall = metrics_from_ranks(
        torch.cat(
            [
                tail_rank,
                head_rank,
            ]
        )
    )

    family_ranks = (
        defaultdict(list)
    )

    relation_ranks = (
        defaultdict(list)
    )

    relation_ids = (
        triples[:, 2]
        .tolist()
    )

    for i, family in enumerate(
        families
    ):

        tr = int(
            tail_rank[i]
        )

        hr = int(
            head_rank[i]
        )

        family_ranks[
            family
        ].extend(
            [
                tr,
                hr,
            ]
        )

        relation = (
            relation_names[
                relation_ids[i]
            ]
        )

        relation_ranks[
            relation
        ].extend(
            [
                tr,
                hr,
            ]
        )

    per_family = {}

    for family, ranks in sorted(
        family_ranks.items()
    ):
        per_family[
            family
        ] = metrics_from_ranks(
            torch.tensor(
                ranks
            )
        )

    per_relation = {}

    for relation, ranks in sorted(
        relation_ranks.items()
    ):
        per_relation[
            relation
        ] = metrics_from_ranks(
            torch.tensor(
                ranks
            )
        )

    return {
        "overall":
            overall,

        "per_family":
            per_family,

        "per_relation":
            per_relation,
    }


# ----------------------------------------------------------------------
# Data preflight
# ----------------------------------------------------------------------

def data_preflight(
    bundle,
    kg,
    seed,
):

    if len(
        bundle.id_to_entity
    ) != 1923:
        raise RuntimeError(
            "Entity-count mismatch."
        )

    if (
        bundle
        .num_base_relations
        != 23
    ):
        raise RuntimeError(
            "Relation-count mismatch."
        )

    if (
        bundle
        .train_data
        .target_edge_index
        .shape[1]
        != 10059
    ):
        raise RuntimeError(
            "Train-count mismatch."
        )

    if (
        bundle
        .valid_data
        .target_edge_index
        .shape[1]
        != 1257
    ):
        raise RuntimeError(
            "Validation-count mismatch."
        )

    if (
        bundle
        .test_data
        .target_edge_index
        .shape[1]
        != 1257
    ):
        raise RuntimeError(
            "Test-count mismatch."
        )

    if list(
        bundle.id_to_entity
    ) != list(
        kg.id_to_entity
    ):
        raise RuntimeError(
            "Entity ID mapping mismatch."
        )

    if list(
        bundle.id_to_relation
    ) != list(
        kg.id_to_relation
    ):
        raise RuntimeError(
            "Relation ID mapping mismatch."
        )

    if len(
        set(
            kg.test_family
        )
    ) != 6:
        raise RuntimeError(
            "Expected six relation families."
        )

    for i, (
        h,
        r,
        t,
    ) in enumerate(
        kg.test.tolist()
    ):

        if (
            kg.test_family[i]
            !=
            kg.relation_family[r]
        ):
            raise RuntimeError(
                f"Family mismatch: row={i}"
            )

        if not bool(
            kg.tail_type_masks[
                r,
                t,
            ]
        ):
            raise RuntimeError(
                f"Gold tail type violation: row={i}"
            )

        if not bool(
            kg.head_type_masks[
                r,
                h,
            ]
        ):
            raise RuntimeError(
                f"Gold head type violation: row={i}"
            )

    print(
        f"[PASS] seed_{seed} "
        f"data/mapping/type/family preflight",
        flush=True,
    )


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def train_run(
    models,
    tasks,
    bundle,
    architecture,
    config,
    protocol,
    training_seed,
    device,
    run_dir,
):

    set_seed(
        training_seed
    )

    model = build_model(
        models,
        bundle.num_model_relations,
        architecture,
    ).to(
        device
    )

    train_data = (
        bundle.train_data
        .to(device)
    )

    valid_data = (
        bundle.valid_data
        .to(device)
    )

    filtered_data = (
        bundle.filtered_data
        .to(device)
    )

    triples = torch.cat(
        [
            train_data
            .target_edge_index,

            train_data
            .target_edge_type
            .unsqueeze(0),
        ],
        dim=0,
    ).t().cpu()

    optimizer = (
        torch.optim.Adam(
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
    )

    max_epochs = int(
        protocol[
            "max_epochs"
        ]
    )

    eval_every = int(
        protocol[
            "eval_every"
        ]
    )

    patience = int(
        protocol[
            "patience"
        ]
    )

    eval_batch_size = int(
        protocol[
            "eval_batch_size"
        ]
    )

    batch_size = int(
        config[
            "batch_size"
        ]
    )

    num_negative = int(
        config[
            "num_negative"
        ]
    )

    temperature = float(
        config[
            "adversarial_temperature"
        ]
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

    start = time.perf_counter()

    for epoch in range(
        1,
        max_epochs + 1,
    ):

        model.train()

        generator = (
            torch.Generator()
            .manual_seed(
                training_seed
                + epoch
            )
        )

        loader = (
            torch_data.DataLoader(
                triples,

                batch_size=
                    batch_size,

                shuffle=True,

                generator=
                    generator,
            )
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

                    num_negative=
                        num_negative,

                    strict=True,
                )
            )

            prediction = model(
                train_data,
                sampled,
            )

            target = (
                torch.zeros_like(
                    prediction
                )
            )

            target[:, 0] = 1.0

            element_loss = (
                F.binary_cross_entropy_with_logits(
                    prediction,
                    target,
                    reduction="none",
                )
            )

            weight = (
                torch.ones_like(
                    prediction
                )
            )

            with torch.no_grad():

                if temperature > 0:

                    weight[
                        :,
                        1:
                    ] = F.softmax(
                        prediction[
                            :,
                            1:
                        ]
                        / temperature,

                        dim=-1,
                    )

                else:

                    weight[
                        :,
                        1:
                    ] = (
                        1.0
                        / num_negative
                    )

            loss = (
                (
                    element_loss
                    * weight
                )
                .sum(dim=-1)
                / weight
                .sum(dim=-1)
            ).mean()

            if not torch.isfinite(
                loss
            ):
                raise RuntimeError(
                    "Non-finite loss."
                )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            optimizer.step()

            count = int(
                batch.shape[0]
            )

            total_loss += (
                float(
                    loss
                    .detach()
                    .cpu()
                )
                * count
            )

            total_count += (
                count
            )

        train_loss = (
            total_loss
            / total_count
        )

        if (
            epoch % eval_every != 0
            and epoch != max_epochs
        ):
            continue

        val_mrr = validation_mrr(
            model,
            tasks,
            valid_data,
            filtered_data,
            eval_batch_size,
        )

        improved = (
            val_mrr
            >
            best_val
            + 1e-8
        )

        if improved:

            best_val = val_mrr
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

            # Diagnostic checkpoint only.
            # Incomplete runs are restarted
            # from the beginning.
            torch.save(
                {
                    "state_dict":
                        best_state,

                    "best_epoch":
                        best_epoch,

                    "best_val_mrr":
                        best_val,

                    "complete":
                        False,
                },

                run_dir
                / "best_checkpoint_incomplete.pt",
            )

        else:

            bad_checks += 1

        record = {
            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "val_mrr":
                val_mrr,

            "improved":
                bool(
                    improved
                ),

            "bad_checks":
                bad_checks,
        }

        history.append(
            record
        )

        save_json(
            run_dir
            / "training_history_incomplete.json",

            history,
        )

        print(
            f"    epoch={epoch:03d} "
            f"loss={train_loss:.6f} "
            f"val_MRR={val_mrr:.6f} "
            f"{'*' if improved else ''}",
            flush=True,
        )

        if (
            bad_checks
            >= patience
        ):
            stopped_early = True
            break

    torch.cuda.synchronize(
        device
    )

    seconds = (
        time.perf_counter()
        - start
    )

    if best_state is None:
        raise RuntimeError(
            "No validation checkpoint."
        )

    model.load_state_dict(
        best_state
    )

    training = {
        "best_val_mrr":
            best_val,

        "best_epoch":
            best_epoch,

        "last_epoch":
            history[-1][
                "epoch"
            ],

        "stopped_early":
            stopped_early,

        "train_seconds":
            seconds,

        "parameters":
            int(
                sum(
                    p.numel()
                    for p in
                    model.parameters()
                )
            ),

        "history":
            history,
    }

    return (
        model,
        training,
    )


# ----------------------------------------------------------------------
# Aggregate
# ----------------------------------------------------------------------

def summary_stats(
    values,
):
    return {
        "mean":
            float(
                statistics.mean(
                    values
                )
            ),

        "sd":
            float(
                statistics.stdev(
                    values
                )
            ),

        "min":
            float(
                min(
                    values
                )
            ),

        "max":
            float(
                max(
                    values
                )
            ),
    }


def aggregate_results(
    output_root,
    protocol,
):

    runs = []

    for benchmark_seed in (
        BENCHMARK_SEEDS
    ):

        for training_seed in (
            TRAINING_SEEDS
        ):

            path = (
                output_root
                / (
                    f"benchmark_"
                    f"{benchmark_seed}"
                )
                / (
                    f"train_"
                    f"{training_seed}"
                )
                / "result.json"
            )

            if not path.exists():
                raise RuntimeError(
                    f"Missing result: {path}"
                )

            obj = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            if obj["status"] != "PASS":
                raise RuntimeError(
                    f"Non-PASS result: {path}"
                )

            runs.append(
                obj
            )

    if len(
        runs
    ) != 10:
        raise RuntimeError(
            "Expected 10 runs."
        )

    metric_names = [
        "MRR",
        "Hits@1",
        "Hits@3",
        "Hits@10",
        "MeanRank",
    ]

    overall = {
        x: []
        for x in metric_names
    }

    typed = {
        x: []
        for x in metric_names
    }

    family = defaultdict(
        lambda:
        defaultdict(list)
    )

    for run in runs:

        raw = (
            run["metrics"]
            ["unconstrained"]
            ["overall"]
        )

        typed_raw = (
            run["metrics"]
            ["type_constrained"]
            ["overall"]
        )

        for metric in metric_names:

            overall[
                metric
            ].append(
                raw[
                    metric
                ]
            )

            typed[
                metric
            ].append(
                typed_raw[
                    metric
                ]
            )

        for family_name, values in (
            run["metrics"]
            ["unconstrained"]
            ["per_family"]
            .items()
        ):

            for metric in metric_names:

                family[
                    family_name
                ][
                    metric
                ].append(
                    values[
                        metric
                    ]
                )

    aggregate = {
        "model":
            "NBFNet",

        "runs":
            10,

        "protocol":
            protocol,

        "unconstrained":
            {
                metric:
                    summary_stats(
                        values
                    )

                for metric, values
                in overall.items()
            },

        "type_constrained":
            {
                metric:
                    summary_stats(
                        values
                    )

                for metric, values
                in typed.items()
            },

        "per_family":
            {
                family_name:
                    {
                        metric:
                            summary_stats(
                                values
                            )

                        for metric, values
                        in metrics.items()
                    }

                for family_name, metrics
                in sorted(
                    family.items()
                )
            },

        "train_seconds":
            summary_stats(
                [
                    run["training"]
                    ["train_seconds"]

                    for run in runs
                ]
            ),

        "evaluation_seconds":
            summary_stats(
                [
                    run[
                        "evaluation_seconds"
                    ]

                    for run in runs
                ]
            ),

        "peak_gpu_gb":
            summary_stats(
                [
                    run[
                        "peak_gpu_gb"
                    ]

                    for run in runs
                ]
            ),
    }

    save_json(
        output_root
        / "aggregate_summary.json",

        aggregate,
    )

    with (
        output_root
        / "run_summary.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        columns = [
            "benchmark_seed",
            "training_seed",
            "best_val_mrr",
            "best_epoch",
            "test_mrr",
            "test_h1",
            "test_h3",
            "test_h10",
            "type_test_mrr",
            "parameters",
            "train_seconds",
            "evaluation_seconds",
            "peak_gpu_gb",
        ]

        writer = (
            csv.DictWriter(
                f,
                fieldnames=columns,
            )
        )

        writer.writeheader()

        for run in runs:

            raw = (
                run["metrics"]
                ["unconstrained"]
                ["overall"]
            )

            typed_raw = (
                run["metrics"]
                ["type_constrained"]
                ["overall"]
            )

            writer.writerow(
                {
                    "benchmark_seed":
                        run[
                            "benchmark_seed"
                        ],

                    "training_seed":
                        run[
                            "training_seed"
                        ],

                    "best_val_mrr":
                        run["training"]
                        ["best_val_mrr"],

                    "best_epoch":
                        run["training"]
                        ["best_epoch"],

                    "test_mrr":
                        raw["MRR"],

                    "test_h1":
                        raw["Hits@1"],

                    "test_h3":
                        raw["Hits@3"],

                    "test_h10":
                        raw["Hits@10"],

                    "type_test_mrr":
                        typed_raw[
                            "MRR"
                        ],

                    "parameters":
                        run["training"]
                        ["parameters"],

                    "train_seconds":
                        run["training"]
                        ["train_seconds"],

                    "evaluation_seconds":
                        run[
                            "evaluation_seconds"
                        ],

                    "peak_gpu_gb":
                        run[
                            "peak_gpu_gb"
                        ],
                }
            )

    print()
    print(
        "=" * 78
    )

    print(
        "NBFNET 10-RUN AGGREGATE"
    )

    print(
        "=" * 78
    )

    print(
        "MRR="
        f"{aggregate['unconstrained']['MRR']['mean']:.6f}"
        " 짹 "
        f"{aggregate['unconstrained']['MRR']['sd']:.6f}"
    )

    print(
        "H@1="
        f"{aggregate['unconstrained']['Hits@1']['mean']:.6f}"
    )

    print(
        "H@3="
        f"{aggregate['unconstrained']['Hits@3']['mean']:.6f}"
    )

    print(
        "H@10="
        f"{aggregate['unconstrained']['Hits@10']['mean']:.6f}"
    )

    print(
        "type-MRR="
        f"{aggregate['type_constrained']['MRR']['mean']:.6f}"
        " 짹 "
        f"{aggregate['type_constrained']['MRR']['sd']:.6f}"
    )

    print()

    print(
        "Family MRR:"
    )

    for family_name in sorted(
        aggregate[
            "per_family"
        ]
    ):

        s = (
            aggregate[
                "per_family"
            ]
            [family_name]
            ["MRR"]
        )

        print(
            f"  {family_name}: "
            f"{s['mean']:.6f} "
            f"짹 {s['sd']:.6f}"
        )


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():

    parser = (
        argparse.ArgumentParser()
    )

    parser.add_argument(
        "--repo",
        default=(
            "third_party/"
            "NBFNet-PyG"
        ),
    )

    parser.add_argument(
        "--data-root",
        default="data",
    )

    parser.add_argument(
        "--selected-config",
        default=(
            "results/"
            "nbfnet_hpo/"
            "selected_config.json"
        ),
    )

    parser.add_argument(
        "--out",
        default=(
            "results/"
            "nbfnet_main_paired"
        ),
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

    data_root = (
        Path(
            args.data_root
        )
        .resolve()
    )

    selected_path = (
        project_root
        / args.selected_config
    ).resolve()

    output_root = (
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

    if not selected_path.exists():
        raise FileNotFoundError(
            selected_path
        )

    sys.path.insert(
        0,
        str(
            project_root
            / "src"
        ),
    )

    sys.path.insert(
        0,
        str(repo),
    )

    # MUST precede NBFNet import.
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

    interface_preflight(
        models,
        tasks,
    )

    from nbfnet_bkg_adapter import (
        load_bkg_for_nbfnet,
    )

    from kgdata import (
        load_kg,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    device = torch.device(
        "cuda:0"
    )

    selected = (
        load_selected_config(
            selected_path
        )
    )

    config = selected[
        "best_config"
    ]

    architecture = selected[
        "architecture"
    ]

    hpo_protocol = selected[
        "protocol"
    ]

    protocol = {
        "model":
            "NBFNet",

        "benchmark_seeds":
            BENCHMARK_SEEDS,

        "training_seeds":
            TRAINING_SEEDS,

        "num_runs":
            10,

        "selected_hpo_trial":
            selected[
                "trial_id"
            ],

        "selected_hpo_val_mrr":
            selected[
                "best_val_mrr"
            ],

        "selected_config":
            config,

        "architecture":
            architecture,

        "max_epochs":
            hpo_protocol[
                "max_epochs"
            ],

        "eval_every":
            hpo_protocol[
                "eval_every"
            ],

        "patience":
            hpo_protocol[
                "patience"
            ],

        "ranking_rule":
            (
                "1 + count("
                "candidate_score > "
                "gold_score)"
            ),

        "test_used_for_selection":
            False,

        "filter_truth":
            (
                "train + validation + test"
            ),

        "scatter_backend":
            "native PyTorch",

        "propagation_backend":
            "standard PyG",

        "gpu":
            torch.cuda
            .get_device_name(0),

        "torch":
            torch.__version__,

        "cuda":
            torch.version.cuda,
    }

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    protocol_path = (
        output_root
        / "protocol.json"
    )

    if protocol_path.exists():

        previous = json.loads(
            protocol_path.read_text(
                encoding="utf-8"
            )
        )

        if previous != protocol:
            raise RuntimeError(
                "Existing protocol differs. "
                "Do not overwrite."
            )

    else:

        save_json(
            protocol_path,
            protocol,
        )

    print(
        "=" * 78
    )

    print(
        "NBFNET 10 PAIRED MAIN RUNS"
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
        "benchmark seeds=",
        BENCHMARK_SEEDS,
    )

    print(
        "training seeds=",
        TRAINING_SEEDS,
    )

    print(
        "selected HPO trial=",
        selected[
            "trial_id"
        ],
    )

    print(
        "selected config=",
        config,
    )

    for benchmark_seed in (
        BENCHMARK_SEEDS
    ):

        data_path = (
            data_root
            / (
                f"seed_"
                f"{benchmark_seed}"
            )
        )

        for training_seed in (
            TRAINING_SEEDS
        ):

            run_dir = (
                output_root
                / (
                    f"benchmark_"
                    f"{benchmark_seed}"
                )
                / (
                    f"train_"
                    f"{training_seed}"
                )
            )

            run_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            result_path = (
                run_dir
                / "result.json"
            )

            checkpoint_path = (
                run_dir
                / "checkpoint.pt"
            )

            if (
                result_path.exists()
                and checkpoint_path.exists()
            ):

                previous = json.loads(
                    result_path.read_text(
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
                        f"[skip] "
                        f"benchmark="
                        f"{benchmark_seed} "
                        f"train="
                        f"{training_seed}",
                        flush=True,
                    )

                    continue

            print()
            print(
                "=" * 78
            )

            print(
                f"benchmark_seed="
                f"{benchmark_seed} "
                f"training_seed="
                f"{training_seed}"
            )

            print(
                "=" * 78
            )

            bundle = (
                load_bkg_for_nbfnet(
                    data_path
                )
            )

            kg = load_kg(
                data_path
            )

            data_preflight(
                bundle,
                kg,
                benchmark_seed,
            )

            model, training = (
                train_run(
                    models,
                    tasks,
                    bundle,
                    architecture,
                    config,
                    hpo_protocol,
                    training_seed,
                    device,
                    run_dir,
                )
            )

            # Reload clean test data.
            eval_bundle = (
                load_bkg_for_nbfnet(
                    data_path
                )
            )

            test_data = (
                eval_bundle
                .test_data
                .to(device)
            )

            filtered_data = (
                eval_bundle
                .filtered_data
                .to(device)
            )

            torch.cuda.synchronize(
                device
            )

            evaluation_start = (
                time.perf_counter()
            )

            unconstrained = (
                evaluate_test(
                    model,
                    tasks,
                    test_data,
                    filtered_data,
                    kg.test_family,
                    kg.id_to_relation,
                    kg.head_type_masks,
                    kg.tail_type_masks,
                    int(
                        hpo_protocol[
                            "eval_batch_size"
                        ]
                    ),
                    False,
                )
            )

            type_constrained = (
                evaluate_test(
                    model,
                    tasks,
                    test_data,
                    filtered_data,
                    kg.test_family,
                    kg.id_to_relation,
                    kg.head_type_masks,
                    kg.tail_type_masks,
                    int(
                        hpo_protocol[
                            "eval_batch_size"
                        ]
                    ),
                    True,
                )
            )

            torch.cuda.synchronize(
                device
            )

            evaluation_seconds = (
                time.perf_counter()
                - evaluation_start
            )

            peak_gpu_gb = (
                torch.cuda
                .max_memory_allocated(
                    device
                )
                / 1024**3
            )

            result = {
                "status":
                    "PASS",

                "model":
                    "NBFNet",

                "benchmark_seed":
                    benchmark_seed,

                "training_seed":
                    training_seed,

                "training":
                    training,

                "metrics":
                    {
                        "unconstrained":
                            unconstrained,

                        "type_constrained":
                            type_constrained,
                    },

                "evaluation_seconds":
                    evaluation_seconds,

                "peak_gpu_gb":
                    peak_gpu_gb,

                "test_scored_after_validation_selection":
                    True,
            }

            torch.save(
                {
                    "state_dict":
                        {
                            key:
                                value
                                .cpu()

                            for key, value
                            in model
                            .state_dict()
                            .items()
                        },

                    "architecture":
                        architecture,

                    "config":
                        config,

                    "result":
                        result,
                },

                checkpoint_path,
            )

            save_json(
                result_path,
                result,
            )

            save_json(
                run_dir
                / "training_history.json",

                training[
                    "history"
                ],
            )

            for temporary in [
                run_dir
                / "best_checkpoint_incomplete.pt",

                run_dir
                / "training_history_incomplete.json",
            ]:

                if temporary.exists():
                    temporary.unlink()

            raw = (
                unconstrained[
                    "overall"
                ]
            )

            print(
                "[PASS] "
                f"MRR={raw['MRR']:.6f} "
                f"H@1={raw['Hits@1']:.6f} "
                f"H@3={raw['Hits@3']:.6f} "
                f"H@10={raw['Hits@10']:.6f} "
                f"type-MRR="
                f"{type_constrained['overall']['MRR']:.6f} "
                f"best_epoch="
                f"{training['best_epoch']} "
                f"train="
                f"{training['train_seconds']:.1f}s "
                f"eval="
                f"{evaluation_seconds:.1f}s "
                f"peak="
                f"{peak_gpu_gb:.2f}GB",
                flush=True,
            )

            del model

            torch.cuda.empty_cache()

    aggregate_results(
        output_root,
        protocol,
    )

    print()
    print(
        "=" * 78
    )

    print(
        "[PASS] NBFNET 10 PAIRED "
        "MAIN RUNS COMPLETED"
    )

    print(
        "=" * 78
    )


if __name__ == "__main__":
    main()
