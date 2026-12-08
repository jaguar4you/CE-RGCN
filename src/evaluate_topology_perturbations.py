from __future__ import annotations

import argparse
import copy
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

import engine
from kgdata import load_kg
from models import build_model


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]
PERTURBATION_SEEDS = [9101, 9203, 9307]

MODELS = [
    "CE-RGCN",
    "CE-RGCN-B",
]

RANDOM_CONDITIONS = [
    "drop_25",
    "drop_50",
    "drop_75",
    "rewired",
]

HARD_GATE_METRICS = [
    "MRR",
    "Hits@1",
    "Hits@3",
    "Hits@10",
]

REPRO_TOL = 1.0e-8


# ============================================================
# Basic I/O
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
        for key in row:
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
# Topology artifacts
# ============================================================

def topology_path(
    root,
    benchmark_seed,
    condition,
    perturbation_seed=None,
):
    base = (
        Path(root)
        / f"seed_{benchmark_seed}"
    )

    if condition in {
        "original",
        "neighbor_off",
    }:
        return (
            base
            / condition
            / "topology.pt"
        )

    if perturbation_seed is None:
        raise ValueError(
            f"{condition} requires perturbation_seed"
        )

    return (
        base
        / f"perturb_{perturbation_seed}"
        / condition
        / "topology.pt"
    )


def load_topology(
    path,
    data,
    benchmark_seed,
    condition,
    perturbation_seed=None,
):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    metadata_path = (
        path.parent
        / "metadata.json"
    )

    if not metadata_path.exists():
        raise FileNotFoundError(
            metadata_path
        )

    metadata = load_json(
        metadata_path
    )

    if not bool(
        metadata.get(
            "pass",
            False,
        )
    ):
        raise RuntimeError(
            f"Topology did not pass preflight: {path}"
        )

    artifact = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    required = {
        "benchmark_seed",
        "perturbation_seed",
        "condition",
        "forward_triples",
        "enc_edge_src",
        "enc_edge_rel",
        "enc_edge_dst",
    }

    missing = (
        required
        - set(
            artifact.keys()
        )
    )

    if missing:
        raise RuntimeError(
            f"{path}: missing keys {sorted(missing)}"
        )

    if int(
        artifact[
            "benchmark_seed"
        ]
    ) != int(
        benchmark_seed
    ):
        raise RuntimeError(
            f"{path}: benchmark mismatch"
        )

    if str(
        artifact[
            "condition"
        ]
    ) != condition:
        raise RuntimeError(
            f"{path}: condition mismatch"
        )

    stored_seed = (
        artifact[
            "perturbation_seed"
        ]
    )

    if perturbation_seed is None:

        if stored_seed is not None:
            raise RuntimeError(
                f"{path}: unexpected perturbation seed"
            )

    else:

        if int(
            stored_seed
        ) != int(
            perturbation_seed
        ):
            raise RuntimeError(
                f"{path}: perturbation seed mismatch"
            )

    forward = (
        artifact[
            "forward_triples"
        ]
        .detach()
        .cpu()
        .long()
    )

    src = (
        artifact[
            "enc_edge_src"
        ]
        .detach()
        .cpu()
        .long()
    )

    rel = (
        artifact[
            "enc_edge_rel"
        ]
        .detach()
        .cpu()
        .long()
    )

    dst = (
        artifact[
            "enc_edge_dst"
        ]
        .detach()
        .cpu()
        .long()
    )

    if (
        forward.ndim != 2
        or forward.shape[1] != 3
    ):
        raise RuntimeError(
            f"{path}: invalid forward triple shape"
        )

    if not (
        len(src)
        == len(rel)
        == len(dst)
    ):
        raise RuntimeError(
            f"{path}: encoder edge length mismatch"
        )

    if len(src) != (
        2 * len(forward)
    ):
        raise RuntimeError(
            f"{path}: encoder edge count "
            "is not 2x forward edges"
        )

    if len(src) > 0:

        if (
            int(src.min()) < 0
            or int(dst.min()) < 0
        ):
            raise RuntimeError(
                f"{path}: negative entity ID"
            )

        if (
            int(src.max())
            >= data.num_entities
            or int(dst.max())
            >= data.num_entities
        ):
            raise RuntimeError(
                f"{path}: entity ID out of range"
            )

        if (
            int(rel.min()) < 0
            or int(rel.max())
            >= 2 * data.num_relations
        ):
            raise RuntimeError(
                f"{path}: encoder relation ID "
                "out of range"
            )

    if condition == "original":

        if not torch.equal(
            src,
            data.enc_edge_src,
        ):
            raise RuntimeError(
                "Original enc_edge_src differs "
                "from KGData"
            )

        if not torch.equal(
            rel,
            data.enc_edge_rel,
        ):
            raise RuntimeError(
                "Original enc_edge_rel differs "
                "from KGData"
            )

        if not torch.equal(
            dst,
            data.enc_edge_dst,
        ):
            raise RuntimeError(
                "Original enc_edge_dst differs "
                "from KGData"
            )

    return {
        "forward_triples":
            forward,

        "enc_edge_src":
            src,

        "enc_edge_rel":
            rel,

        "enc_edge_dst":
            dst,

        "metadata":
            metadata,
    }


def topology_view(
    data,
    artifact,
):
    """
    Only the encoder topology is replaced.

    train/valid/test triples, all-true filtering sets,
    type masks, relation metadata, and entity metadata
    remain unchanged.
    """

    view = copy.copy(
        data
    )

    view.enc_edge_src = (
        artifact[
            "enc_edge_src"
        ].clone()
    )

    view.enc_edge_rel = (
        artifact[
            "enc_edge_rel"
        ].clone()
    )

    view.enc_edge_dst = (
        artifact[
            "enc_edge_dst"
        ].clone()
    )

    return view


# ============================================================
# Evaluation
# ============================================================

def evaluate_detailed(
    model,
    data,
    type_constrained,
    batch_size,
):
    was_training = (
        model.training
    )

    model.eval()

    triples = data.test

    with torch.no_grad():

        tail = (
            engine._filtered_ranks_tail(
                model,
                data,
                triples,
                type_constrained=
                    type_constrained,
                batch_size=
                    batch_size,
            )
        )

        head = (
            engine._filtered_ranks_head(
                model,
                data,
                triples,
                type_constrained=
                    type_constrained,
                batch_size=max(
                    4,
                    batch_size // 2,
                ),
            )
        )

    overall = (
        engine.metrics_from_ranks(
            tail + head
        )
    )

    family_ranks = defaultdict(
        list
    )

    relation_ranks = defaultdict(
        list
    )

    relation_ids = (
        triples[:, 1].tolist()
    )

    for (
        family,
        relation_id,
        tail_rank,
        head_rank,
    ) in zip(
        data.test_family,
        relation_ids,
        tail,
        head,
    ):

        family_ranks[
            family
        ].extend(
            [
                tail_rank,
                head_rank,
            ]
        )

        relation_ranks[
            int(
                relation_id
            )
        ].extend(
            [
                tail_rank,
                head_rank,
            ]
        )

    family_metrics = {}

    for family, ranks in (
        sorted(
            family_ranks.items()
        )
    ):

        metrics = (
            engine.metrics_from_ranks(
                ranks
            )
        )

        metrics[
            "n_rank_queries"
        ] = len(
            ranks
        )

        family_metrics[
            family
        ] = metrics

    relation_metrics = {}

    for relation_id, ranks in (
        sorted(
            relation_ranks.items()
        )
    ):

        metrics = (
            engine.metrics_from_ranks(
                ranks
            )
        )

        metrics[
            "n_rank_queries"
        ] = len(
            ranks
        )

        relation_metrics[
            relation_id
        ] = metrics

    if was_training:
        model.train()

    return {
        "overall":
            overall,

        "family":
            family_metrics,

        "relation":
            relation_metrics,

        "n_rank_queries":
            len(tail)
            + len(head),
    }


# ============================================================
# Reproduction validation
# ============================================================

def main_metric_tree(
    result,
):
    tree = dict(
        result[
            "overall"
        ]
    )

    tree[
        "per_family"
    ] = {
        family: {
            key: value
            for key, value
            in metrics.items()
            if key
            != "n_rank_queries"
        }
        for family, metrics
        in result[
            "family"
        ].items()
    }

    return tree


def compare_tree(
    actual,
    expected,
    prefix="",
):
    """
    Diagnostic-only comparison.

    MeanRank and per-family metrics are included here,
    but they do NOT determine the hard reproduction gate.
    """

    max_diff = 0.0
    count = 0
    worst = ""

    for key, expected_value in (
        expected.items()
    ):

        name = (
            f"{prefix}.{key}"
            if prefix
            else str(key)
        )

        if isinstance(
            expected_value,
            dict,
        ):

            if (
                key not in actual
                or not isinstance(
                    actual[key],
                    dict,
                )
            ):
                raise RuntimeError(
                    f"Missing diagnostic subtree: {name}"
                )

            (
                diff,
                sub_count,
                sub_worst,
            ) = compare_tree(
                actual[key],
                expected_value,
                name,
            )

            count += sub_count

            if diff > max_diff:
                max_diff = diff
                worst = sub_worst

        elif isinstance(
            expected_value,
            (
                int,
                float,
            ),
        ):

            if key not in actual:
                raise RuntimeError(
                    f"Missing diagnostic metric: {name}"
                )

            diff = abs(
                float(
                    actual[key]
                )
                - float(
                    expected_value
                )
            )

            count += 1

            if diff > max_diff:
                max_diff = diff
                worst = name

    return (
        max_diff,
        count,
        worst,
    )


def hard_gate_comparison(
    actual,
    expected,
):
    """
    Hard reproduction gate.

    Only overall:
      MRR
      Hits@1
      Hits@3
      Hits@10

    are used.
    """

    rows = []

    max_diff = 0.0
    worst = ""

    for key in (
        HARD_GATE_METRICS
    ):

        if (
            key not in actual
            or key not in expected
        ):
            raise RuntimeError(
                f"Missing hard-gate metric: {key}"
            )

        actual_value = float(
            actual[key]
        )

        stored_value = float(
            expected[key]
        )

        diff = abs(
            actual_value
            - stored_value
        )

        rows.append(
            {
                "metric":
                    key,

                "actual":
                    actual_value,

                "stored":
                    stored_value,

                "abs_diff":
                    diff,
            }
        )

        if diff > max_diff:
            max_diff = diff
            worst = key

    return (
        max_diff,
        worst,
        rows,
    )


# ============================================================
# Model loading
# ============================================================

def load_model(
    checkpoint_root,
    benchmark_seed,
    training_seed,
    model_name,
    data,
    device,
):
    model_root = (
        Path(
            checkpoint_root
        )
        / f"benchmark_{benchmark_seed}"
        / f"train_{training_seed}"
        / model_name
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
        map_location=device,
        weights_only=False,
    )

    if (
        "state_dict"
        not in checkpoint
        or "config"
        not in checkpoint
    ):
        raise RuntimeError(
            f"Invalid checkpoint: {checkpoint_path}"
        )

    config = dict(
        checkpoint[
            "config"
        ]
    )

    model = build_model(
        model_name,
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
        load_json(
            metrics_path
        ),
    )


# ============================================================
# Result storage
# ============================================================

def base_row(
    benchmark_seed,
    training_seed,
    model_name,
    condition,
    perturbation_seed,
    protocol,
    artifact,
):
    metadata = (
        artifact[
            "metadata"
        ]
    )

    return {
        "benchmark_seed":
            benchmark_seed,

        "training_seed":
            training_seed,

        "model":
            model_name,

        "condition":
            condition,

        "perturbation_seed":
            (
                ""
                if perturbation_seed
                is None
                else perturbation_seed
            ),

        "protocol":
            protocol,

        "forward_edges":
            int(
                metadata.get(
                    "forward_edges",
                    len(
                        artifact[
                            "forward_triples"
                        ]
                    ),
                )
            ),

        "encoder_edges":
            int(
                metadata.get(
                    "encoder_edges",
                    len(
                        artifact[
                            "enc_edge_src"
                        ]
                    ),
                )
            ),

        "retained_fraction":
            float(
                metadata.get(
                    "retained_fraction",
                    0.0,
                )
            ),

        "changed_fraction":
            float(
                metadata.get(
                    "changed_fraction",
                    0.0,
                )
            ),
    }


def append_rows(
    raw_rows,
    family_rows,
    relation_rows,
    result,
    data,
    benchmark_seed,
    training_seed,
    model_name,
    condition,
    perturbation_seed,
    protocol,
    artifact,
):
    common = base_row(
        benchmark_seed,
        training_seed,
        model_name,
        condition,
        perturbation_seed,
        protocol,
        artifact,
    )

    raw_rows.append(
        {
            **common,

            "n_rank_queries":
                result[
                    "n_rank_queries"
                ],

            **result[
                "overall"
            ],
        }
    )

    for family, metrics in (
        result[
            "family"
        ].items()
    ):

        family_rows.append(
            {
                **common,

                "family":
                    family,

                **metrics,
            }
        )

    for relation_id, metrics in (
        result[
            "relation"
        ].items()
    ):

        relation_rows.append(
            {
                **common,

                "relation_id":
                    relation_id,

                "relation":
                    data.id_to_relation[
                        relation_id
                    ],

                "family":
                    data.relation_family[
                        relation_id
                    ],

                **metrics,
            }
        )


# ============================================================
# Conditions
# ============================================================

def all_conditions():
    conditions = [
        (
            "original",
            None,
        ),
        (
            "neighbor_off",
            None,
        ),
    ]

    for condition in (
        RANDOM_CONDITIONS
    ):

        for perturbation_seed in (
            PERTURBATION_SEEDS
        ):

            conditions.append(
                (
                    condition,
                    perturbation_seed,
                )
            )

    return conditions


def perturbation_conditions():
    return [
        item
        for item in all_conditions()
        if item[0]
        != "original"
    ]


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
        "--topology-root",
        default=(
            "results/topology_preflight"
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
            "results/topology_evaluation"
        ),
    )

    parser.add_argument(
        "--device",
        default="auto",
    )

    args = parser.parse_args()

    device = (
        engine.device_from_arg(
            args.device
        )
    )

    out_root = Path(
        args.out
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 76)
    print(
        "CE-RGCN TOPOLOGY PERTURBATION EVALUATION"
    )
    print("=" * 76)

    print(
        "device:",
        device,
    )

    print(
        "hard reproduction metrics:",
        HARD_GATE_METRICS,
    )

    print(
        "reproduction tolerance:",
        REPRO_TOL,
    )

    # ========================================================
    # Phase 1A
    # ========================================================

    print()
    print("=" * 76)
    print(
        "PHASE 1A - TOPOLOGY ARTIFACT PRECHECK"
    )
    print("=" * 76)

    artifact_count = 0

    for benchmark_seed in (
        BENCHMARK_SEEDS
    ):

        data = load_kg(
            Path(
                args.data_root
            )
            / f"seed_{benchmark_seed}"
        )

        for (
            condition,
            perturbation_seed,
        ) in all_conditions():

            load_topology(
                topology_path(
                    args.topology_root,
                    benchmark_seed,
                    condition,
                    perturbation_seed,
                ),
                data,
                benchmark_seed,
                condition,
                perturbation_seed,
            )

            artifact_count += 1

    print(
        "Topology artifacts validated:",
        artifact_count,
    )

    print(
        "TOPOLOGY ARTIFACT PRECHECK PASSED"
    )

    # ========================================================
    # Phase 1B
    # ========================================================

    print()
    print("=" * 76)
    print(
        "PHASE 1B - ORIGINAL TOPOLOGY "
        "REPRODUCTION PRECHECK"
    )
    print("=" * 76)

    precheck_rows = []
    hard_gate_rows = []

    raw_rows = []
    family_rows = []
    relation_rows = []

    for benchmark_seed in (
        BENCHMARK_SEEDS
    ):

        data = load_kg(
            Path(
                args.data_root
            )
            / f"seed_{benchmark_seed}"
        )

        original_artifact = (
            load_topology(
                topology_path(
                    args.topology_root,
                    benchmark_seed,
                    "original",
                ),
                data,
                benchmark_seed,
                "original",
            )
        )

        original_data = (
            topology_view(
                data,
                original_artifact,
            )
        )

        neighbor_artifact = (
            load_topology(
                topology_path(
                    args.topology_root,
                    benchmark_seed,
                    "neighbor_off",
                ),
                data,
                benchmark_seed,
                "neighbor_off",
            )
        )

        for training_seed in (
            TRAINING_SEEDS
        ):

            for model_name in (
                MODELS
            ):

                (
                    model,
                    config,
                    stored,
                ) = load_model(
                    args.checkpoint_root,
                    benchmark_seed,
                    training_seed,
                    model_name,
                    data,
                    device,
                )

                batch_size = int(
                    config.get(
                        "eval_batch_size",
                        32,
                    )
                )

                plain = evaluate_detailed(
                    model,
                    original_data,
                    False,
                    batch_size,
                )

                typed = evaluate_detailed(
                    model,
                    original_data,
                    True,
                    batch_size,
                )

                # --------------------------------------------
                # HARD GATE
                # --------------------------------------------

                (
                    plain_hard_diff,
                    plain_hard_worst,
                    plain_gate_rows,
                ) = hard_gate_comparison(
                    plain[
                        "overall"
                    ],
                    stored[
                        "unconstrained"
                    ],
                )

                (
                    typed_hard_diff,
                    typed_hard_worst,
                    typed_gate_rows,
                ) = hard_gate_comparison(
                    typed[
                        "overall"
                    ],
                    stored[
                        "type_constrained"
                    ],
                )

                hard_max_diff = max(
                    plain_hard_diff,
                    typed_hard_diff,
                )

                hard_pass = bool(
                    hard_max_diff
                    <= REPRO_TOL
                )

                for row in (
                    plain_gate_rows
                ):

                    hard_gate_rows.append(
                        {
                            "benchmark_seed":
                                benchmark_seed,

                            "training_seed":
                                training_seed,

                            "model":
                                model_name,

                            "protocol":
                                "unconstrained",

                            **row,

                            "tolerance":
                                REPRO_TOL,

                            "pass":
                                row[
                                    "abs_diff"
                                ]
                                <= REPRO_TOL,
                        }
                    )

                for row in (
                    typed_gate_rows
                ):

                    hard_gate_rows.append(
                        {
                            "benchmark_seed":
                                benchmark_seed,

                            "training_seed":
                                training_seed,

                            "model":
                                model_name,

                            "protocol":
                                "type_constrained",

                            **row,

                            "tolerance":
                                REPRO_TOL,

                            "pass":
                                row[
                                    "abs_diff"
                                ]
                                <= REPRO_TOL,
                        }
                    )

                # --------------------------------------------
                # FULL DIAGNOSTICS
                # --------------------------------------------

                (
                    plain_diag_diff,
                    plain_diag_count,
                    plain_diag_worst,
                ) = compare_tree(
                    main_metric_tree(
                        plain
                    ),
                    stored[
                        "unconstrained"
                    ],
                )

                (
                    typed_diag_diff,
                    typed_diag_count,
                    typed_diag_worst,
                ) = compare_tree(
                    main_metric_tree(
                        typed
                    ),
                    stored[
                        "type_constrained"
                    ],
                )

                diagnostic_max_diff = max(
                    plain_diag_diff,
                    typed_diag_diff,
                )

                precheck_rows.append(
                    {
                        "benchmark_seed":
                            benchmark_seed,

                        "training_seed":
                            training_seed,

                        "model":
                            model_name,

                        "hard_plain_max_abs_diff":
                            plain_hard_diff,

                        "hard_plain_worst":
                            plain_hard_worst,

                        "hard_typed_max_abs_diff":
                            typed_hard_diff,

                        "hard_typed_worst":
                            typed_hard_worst,

                        "hard_max_abs_diff":
                            hard_max_diff,

                        "hard_tolerance":
                            REPRO_TOL,

                        "hard_pass":
                            hard_pass,

                        "diagnostic_plain_values":
                            plain_diag_count,

                        "diagnostic_typed_values":
                            typed_diag_count,

                        "diagnostic_plain_max_abs_diff":
                            plain_diag_diff,

                        "diagnostic_plain_worst":
                            plain_diag_worst,

                        "diagnostic_typed_max_abs_diff":
                            typed_diag_diff,

                        "diagnostic_typed_worst":
                            typed_diag_worst,

                        "diagnostic_max_abs_diff":
                            diagnostic_max_diff,
                    }
                )

                if not hard_pass:

                    write_csv(
                        out_root
                        / (
                            "precheck_original_"
                            "reproduction.csv"
                        ),
                        precheck_rows,
                    )

                    write_csv(
                        out_root
                        / (
                            "precheck_hard_gate_"
                            "metrics.csv"
                        ),
                        hard_gate_rows,
                    )

                    raise RuntimeError(
                        "Original hard-gate "
                        "reproduction FAILED: "
                        f"benchmark={benchmark_seed}, "
                        f"train={training_seed}, "
                        f"model={model_name}, "
                        f"max_diff="
                        f"{hard_max_diff:.3e}"
                    )

                # --------------------------------------------
                # Save Original result
                # --------------------------------------------

                append_rows(
                    raw_rows,
                    family_rows,
                    relation_rows,
                    plain,
                    data,
                    benchmark_seed,
                    training_seed,
                    model_name,
                    "original",
                    None,
                    "unconstrained",
                    original_artifact,
                )

                append_rows(
                    raw_rows,
                    family_rows,
                    relation_rows,
                    typed,
                    data,
                    benchmark_seed,
                    training_seed,
                    model_name,
                    "original",
                    None,
                    "type_constrained",
                    original_artifact,
                )

                # --------------------------------------------
                # Neighbor-off sanity check
                # --------------------------------------------

                if (
                    benchmark_seed
                    == BENCHMARK_SEEDS[0]
                    and training_seed
                    == TRAINING_SEEDS[0]
                ):

                    off_data = (
                        topology_view(
                            data,
                            neighbor_artifact,
                        )
                    )

                    with torch.no_grad():

                        encoded = (
                            model.encode(
                                off_data
                            )
                        )

                    expected_shape = (
                        data.num_entities,
                        2 * int(
                            model.d
                        ),
                    )

                    if tuple(
                        encoded.shape
                    ) != expected_shape:

                        raise RuntimeError(
                            "neighbor_off encoded "
                            "shape mismatch: "
                            f"{tuple(encoded.shape)} "
                            f"!= {expected_shape}"
                        )

                    if not bool(
                        torch.isfinite(
                            encoded
                        ).all().item()
                    ):

                        raise RuntimeError(
                            "neighbor_off produced "
                            "non-finite embeddings"
                        )

                diagnostic_note = ""

                if (
                    diagnostic_max_diff
                    > REPRO_TOL
                ):

                    diagnostic_note = (
                        " diagnostic_diff="
                        f"{diagnostic_max_diff:.3e}"
                    )

                print(
                    f"[PASS] "
                    f"benchmark={benchmark_seed} "
                    f"train={training_seed} "
                    f"model={model_name} "
                    f"hard_diff="
                    f"{hard_max_diff:.3e}"
                    f"{diagnostic_note}",
                    flush=True,
                )

                del model

                if (
                    device.type
                    == "cuda"
                ):
                    torch.cuda.empty_cache()

    write_csv(
        out_root
        / "precheck_original_reproduction.csv",
        precheck_rows,
    )

    write_csv(
        out_root
        / "precheck_hard_gate_metrics.csv",
        hard_gate_rows,
    )

    print()
    print(
        "ORIGINAL TOPOLOGY "
        "HARD-GATE REPRODUCTION PASSED"
    )

    print(
        "MeanRank/per-family differences are "
        "retained as diagnostics only."
    )

    # ========================================================
    # Phase 2
    # ========================================================

    print()
    print("=" * 76)
    print(
        "PHASE 2 - INFERENCE-ONLY "
        "TOPOLOGY EVALUATION"
    )
    print("=" * 76)

    for benchmark_seed in (
        BENCHMARK_SEEDS
    ):

        data = load_kg(
            Path(
                args.data_root
            )
            / f"seed_{benchmark_seed}"
        )

        artifacts = {}

        for (
            condition,
            perturbation_seed,
        ) in perturbation_conditions():

            artifacts[
                (
                    condition,
                    perturbation_seed,
                )
            ] = load_topology(
                topology_path(
                    args.topology_root,
                    benchmark_seed,
                    condition,
                    perturbation_seed,
                ),
                data,
                benchmark_seed,
                condition,
                perturbation_seed,
            )

        for training_seed in (
            TRAINING_SEEDS
        ):

            for model_name in (
                MODELS
            ):

                (
                    model,
                    config,
                    _,
                ) = load_model(
                    args.checkpoint_root,
                    benchmark_seed,
                    training_seed,
                    model_name,
                    data,
                    device,
                )

                batch_size = int(
                    config.get(
                        "eval_batch_size",
                        32,
                    )
                )

                print()
                print(
                    f"benchmark={benchmark_seed} "
                    f"train={training_seed} "
                    f"model={model_name}",
                    flush=True,
                )

                for (
                    condition,
                    perturbation_seed,
                ) in perturbation_conditions():

                    artifact = (
                        artifacts[
                            (
                                condition,
                                perturbation_seed,
                            )
                        ]
                    )

                    perturbed_data = (
                        topology_view(
                            data,
                            artifact,
                        )
                    )

                    plain = (
                        evaluate_detailed(
                            model,
                            perturbed_data,
                            False,
                            batch_size,
                        )
                    )

                    typed = (
                        evaluate_detailed(
                            model,
                            perturbed_data,
                            True,
                            batch_size,
                        )
                    )

                    append_rows(
                        raw_rows,
                        family_rows,
                        relation_rows,
                        plain,
                        data,
                        benchmark_seed,
                        training_seed,
                        model_name,
                        condition,
                        perturbation_seed,
                        "unconstrained",
                        artifact,
                    )

                    append_rows(
                        raw_rows,
                        family_rows,
                        relation_rows,
                        typed,
                        data,
                        benchmark_seed,
                        training_seed,
                        model_name,
                        condition,
                        perturbation_seed,
                        "type_constrained",
                        artifact,
                    )

                    perturbation_text = (
                        "-"
                        if perturbation_seed
                        is None
                        else str(
                            perturbation_seed
                        )
                    )

                    print(
                        f"  "
                        f"{condition:12s} "
                        f"pseed="
                        f"{perturbation_text:4s} "
                        f"MRR="
                        f"{plain['overall']['MRR']:.6f} "
                        f"type-MRR="
                        f"{typed['overall']['MRR']:.6f}",
                        flush=True,
                    )

                # Partial results are preserved after
                # each trained model completes.
                write_csv(
                    out_root
                    / "raw_metrics.csv",
                    raw_rows,
                )

                write_csv(
                    out_root
                    / "family_metrics.csv",
                    family_rows,
                )

                write_csv(
                    out_root
                    / "relation_metrics.csv",
                    relation_rows,
                )

                del model

                if (
                    device.type
                    == "cuda"
                ):
                    torch.cuda.empty_cache()

    # ========================================================
    # Protocol
    # ========================================================

    protocol = {
        "benchmark_seeds":
            BENCHMARK_SEEDS,

        "training_seeds":
            TRAINING_SEEDS,

        "perturbation_seeds":
            PERTURBATION_SEEDS,

        "models":
            MODELS,

        "conditions":
            [
                "original",
                "drop_25",
                "drop_50",
                "drop_75",
                "rewired",
                "neighbor_off",
            ],

        "no_retraining":
            True,

        "checkpoint_parameters_fixed":
            True,

        "train_validation_test_fixed":
            True,

        "filtered_truth_sets_fixed":
            True,

        "type_masks_fixed":
            True,

        "only_encoder_topology_changed":
            True,

        "primary_metric":
            "unconstrained filtered MRR",

        "hard_reproduction_metrics":
            HARD_GATE_METRICS,

        "hard_reproduction_protocols":
            [
                "unconstrained",
                "type_constrained",
            ],

        "hard_reproduction_tolerance":
            REPRO_TOL,

        "mean_rank_is_diagnostic_only":
            True,

        "per_family_reproduction_is_diagnostic_only":
            True,

        "per_family_metrics_saved_for_analysis":
            True,

        "per_relation_metrics_saved_for_analysis":
            True,

        "statistics_performed":
            False,
    }

    save_json(
        out_root
        / "protocol.json",
        protocol,
    )

    print()
    print("=" * 76)
    print(
        "TOPOLOGY EVALUATION COMPLETED"
    )
    print("=" * 76)

    print()
    print(
        "Outputs:"
    )

    print(
        out_root
        / "precheck_original_reproduction.csv"
    )

    print(
        out_root
        / "precheck_hard_gate_metrics.csv"
    )

    print(
        out_root
        / "raw_metrics.csv"
    )

    print(
        out_root
        / "family_metrics.csv"
    )

    print(
        out_root
        / "relation_metrics.csv"
    )

    print(
        out_root
        / "protocol.json"
    )


if __name__ == "__main__":
    main()
