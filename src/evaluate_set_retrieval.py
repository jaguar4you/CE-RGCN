from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import List, Set

import torch

import preflight_set_retrieval as preflight
from engine import device_from_arg
from kgdata import load_kg


K_VALUES = [5, 10]

EXPECTED_PREFLIGHT_ROWS = {
    "query_audit.csv": 10,
    "checkpoint_audit.csv": 40,
    "metric_consistency.csv": 160,
}

EXPECTED_RUN_ROWS = (
    len(preflight.BENCHMARK_SEEDS)
    * len(preflight.TRAINING_SEEDS)
    * len(preflight.MODELS)
    * len(preflight.TARGET_RELATIONS)
    * len(preflight.PROTOCOLS)
)


# ============================================================
# I/O
# ============================================================

def read_csv(path: Path) -> List[dict]:
    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:
        return list(csv.DictReader(f))


def write_csv_atomic(
    path: Path,
    rows: List[dict],
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = Path(str(path) + ".tmp")

    if not rows:
        temp.write_text(
            "",
            encoding="utf-8",
        )
        os.replace(temp, path)
        return

    fields = []
    seen = set()

    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)

    with temp.open(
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

    os.replace(temp, path)


def write_json_atomic(
    path: Path,
    obj,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = Path(str(path) + ".tmp")

    temp.write_text(
        json.dumps(
            obj,
            indent=2,
        ),
        encoding="utf-8",
    )

    os.replace(temp, path)


def csv_bool(value) -> bool:
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def resolved(path: Path) -> str:
    return str(path.resolve())


# ============================================================
# Phase-1 artifact validation
# ============================================================

def validate_phase1(
    root: Path,
    main_root: Path,
    converged_root: Path,
):
    query_file = root / "query_audit.csv"
    checkpoint_file = root / "checkpoint_audit.csv"
    consistency_file = root / "metric_consistency.csv"
    protocol_file = root / "protocol.json"

    for path in (
        query_file,
        checkpoint_file,
        consistency_file,
        protocol_file,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    query_rows = read_csv(query_file)
    checkpoint_rows = read_csv(checkpoint_file)
    consistency_rows = read_csv(consistency_file)

    tables = {
        "query_audit.csv": query_rows,
        "checkpoint_audit.csv": checkpoint_rows,
        "metric_consistency.csv": consistency_rows,
    }

    for filename, expected in EXPECTED_PREFLIGHT_ROWS.items():
        rows = tables[filename]

        if len(rows) != expected:
            raise RuntimeError(
                f"{filename}: "
                f"{len(rows)} rows, "
                f"expected {expected}"
            )

        if any(
            not csv_bool(
                row.get("pass", False)
            )
            for row in rows
        ):
            raise RuntimeError(
                f"{filename}: failed audit row exists"
            )

    protocol = json.loads(
        protocol_file.read_text(
            encoding="utf-8"
        )
    )

    if protocol.get("pass") is not True:
        raise RuntimeError(
            "Phase-1 protocol pass != true"
        )

    if (
        protocol.get("benchmark_seeds")
        != preflight.BENCHMARK_SEEDS
    ):
        raise RuntimeError(
            "Benchmark seed mismatch"
        )

    if (
        protocol.get("training_seeds")
        != preflight.TRAINING_SEEDS
    ):
        raise RuntimeError(
            "Training seed mismatch"
        )

    if (
        protocol.get("models")
        != preflight.MODELS
    ):
        raise RuntimeError(
            "Model-list mismatch"
        )

    if (
        protocol.get("target_relations")
        != preflight.TARGET_RELATIONS
    ):
        raise RuntimeError(
            "Relation-list mismatch"
        )

    if (
        protocol.get("protocols")
        != preflight.PROTOCOLS
    ):
        raise RuntimeError(
            "Protocol-list mismatch"
        )

    stored_roots = protocol.get(
        "model_roots",
        {},
    )

    expected_roots = {
        "R-GCN":
            resolved(main_root),

        "ComplEx":
            resolved(converged_root),

        "CE-RGCN":
            resolved(converged_root),

        "CE-RGCN-B":
            resolved(converged_root),
    }

    for model_name, expected_root in (
        expected_roots.items()
    ):
        stored = stored_roots.get(
            model_name
        )

        if stored is None:
            raise RuntimeError(
                f"Missing Phase-1 root "
                f"for {model_name}"
            )

        if (
            resolved(Path(stored))
            != expected_root
        ):
            raise RuntimeError(
                f"Phase-1 root mismatch "
                f"for {model_name}"
            )

    # Exact Phase-1 combination coverage.
    expected_query_keys = {
        (
            bseed,
            relation,
        )
        for bseed in preflight.BENCHMARK_SEEDS
        for relation in preflight.TARGET_RELATIONS
    }

    actual_query_keys = {
        (
            int(row["benchmark_seed"]),
            row["relation"],
        )
        for row in query_rows
    }

    if (
        actual_query_keys
        != expected_query_keys
    ):
        raise RuntimeError(
            "Phase-1 query coverage mismatch"
        )

    expected_checkpoint_keys = {
        (
            bseed,
            tseed,
            model,
        )
        for bseed in preflight.BENCHMARK_SEEDS
        for tseed in preflight.TRAINING_SEEDS
        for model in preflight.MODELS
    }

    actual_checkpoint_keys = {
        (
            int(row["benchmark_seed"]),
            int(row["training_seed"]),
            row["model"],
        )
        for row in checkpoint_rows
    }

    if (
        actual_checkpoint_keys
        != expected_checkpoint_keys
    ):
        raise RuntimeError(
            "Phase-1 checkpoint coverage mismatch"
        )

    expected_consistency_keys = {
        (
            bseed,
            tseed,
            model,
            relation,
            protocol_name,
        )
        for bseed in preflight.BENCHMARK_SEEDS
        for tseed in preflight.TRAINING_SEEDS
        for model in preflight.MODELS
        for relation in preflight.TARGET_RELATIONS
        for protocol_name in preflight.PROTOCOLS
    }

    actual_consistency_keys = {
        (
            int(row["benchmark_seed"]),
            int(row["training_seed"]),
            row["model"],
            row["relation"],
            row["protocol"],
        )
        for row in consistency_rows
    }

    if (
        actual_consistency_keys
        != expected_consistency_keys
    ):
        raise RuntimeError(
            "Phase-1 consistency coverage mismatch"
        )

    # Phase-1 hard gates.
    for row in consistency_rows:

        if int(
            row["filter_mask_mismatch_count"]
        ) != 0:
            raise RuntimeError(
                "Phase-1 filtering mismatch exists"
            )

        if int(
            row["rank_mismatch_count"]
        ) != 0:
            raise RuntimeError(
                "Phase-1 rank mismatch exists"
            )

        if int(
            row["nonfinite_gold_score_count"]
        ) != 0:
            raise RuntimeError(
                "Phase-1 non-finite score exists"
            )

        if float(
            row["max_abs_ap_rr_diff"]
        ) != 0.0:
            raise RuntimeError(
                "Phase-1 AP/RR check failed"
            )

    return {
        "query_rows": query_rows,
        "checkpoint_rows": checkpoint_rows,
        "consistency_rows": consistency_rows,
        "protocol": protocol,
    }


# ============================================================
# Metric definitions
# ============================================================

def f1_value(
    precision: float,
    recall: float,
):
    if precision + recall == 0.0:
        return 0.0

    return (
        2.0
        * precision
        * recall
        / (
            precision
            + recall
        )
    )


def evaluate_query(
    scores: torch.Tensor,
    gold: Set[int],
):
    if not gold:
        raise RuntimeError(
            "Empty gold set"
        )

    finite_mask = torch.isfinite(
        scores
    )

    finite_ids = torch.nonzero(
        finite_mask,
        as_tuple=False,
    ).flatten()

    candidate_count = int(
        finite_ids.numel()
    )

    if candidate_count < 10:
        raise RuntimeError(
            f"Only {candidate_count} "
            "eligible candidates"
        )

    for entity_id in gold:

        if not bool(
            finite_mask[
                entity_id
            ].item()
        ):
            raise RuntimeError(
                f"Gold entity {entity_id} "
                "was filtered"
            )

    candidate_scores = (
        scores[
            finite_ids
        ]
    )

    # Deterministic total order.
    #
    # finite_ids are ascending entity IDs.
    # Stable descending score sort therefore gives:
    #
    #   primary   : score descending
    #   secondary : entity ID ascending
    #
    order = torch.argsort(
        candidate_scores,
        descending=True,
        stable=True,
    )

    ranked_ids_tensor = (
        finite_ids[
            order
        ]
    )

    ranked_scores = (
        candidate_scores[
            order
        ]
    )

    ranked_ids = (
        ranked_ids_tensor
        .cpu()
        .tolist()
    )

    # --------------------------------------------------------
    # Tie diagnostics
    # --------------------------------------------------------

    gold_tied_entities = 0

    for entity_id in gold:

        target_score = (
            scores[
                entity_id
            ]
        )

        tie_size = int(
            (
                finite_mask
                & (
                    scores
                    == target_score
                )
            )
            .sum()
            .item()
        )

        if tie_size > 1:
            gold_tied_entities += 1

    singleton_gold_tied = (
        len(gold) == 1
        and gold_tied_entities > 0
    )

    top5_boundary_tie = bool(
        (
            ranked_scores[4]
            == ranked_scores[5]
        ).item()
    )

    top10_boundary_tie = bool(
        (
            ranked_scores[9]
            == ranked_scores[10]
        ).item()
    )

    # --------------------------------------------------------
    # Average Precision
    # --------------------------------------------------------

    hit_count = 0
    precision_sum = 0.0

    for rank, entity_id in enumerate(
        ranked_ids,
        start=1,
    ):

        if entity_id in gold:

            hit_count += 1

            precision_sum += (
                hit_count
                / rank
            )

            if (
                hit_count
                == len(gold)
            ):
                break

    if (
        hit_count
        != len(gold)
    ):
        raise RuntimeError(
            "Not all gold entities "
            "were found in ranking"
        )

    average_precision = (
        precision_sum
        / len(gold)
    )

    # --------------------------------------------------------
    # Link-prediction consistency diagnostic
    # --------------------------------------------------------
    #
    # Existing engine:
    #
    # rank = 1 + count(score > target)
    #
    # With a UNIQUE gold score this must equal
    # deterministic ranking exactly.
    #
    # With an exact score tie it need not, because
    # the old metric uses optimistic strict rank
    # while set retrieval needs a total ordering.
    #
    singleton_strict_rr = None

    singleton_ap_rr_diff = 0.0
    unique_singleton_ap_rr_diff = 0.0

    if len(gold) == 1:

        entity_id = next(
            iter(gold)
        )

        target_score = (
            scores[
                entity_id
            ]
        )

        strict_rank = (
            1
            + int(
                (
                    finite_mask
                    & (
                        scores
                        > target_score
                    )
                )
                .sum()
                .item()
            )
        )

        singleton_strict_rr = (
            1.0
            / strict_rank
        )

        singleton_ap_rr_diff = abs(
            average_precision
            - singleton_strict_rr
        )

        if not singleton_gold_tied:

            unique_singleton_ap_rr_diff = (
                singleton_ap_rr_diff
            )

    result = {
        "candidate_count":
            candidate_count,

        "gold_size":
            len(gold),

        "AP":
            average_precision,

        "gold_tied_entities":
            gold_tied_entities,

        "singleton_gold_tied":
            singleton_gold_tied,

        "top5_boundary_tie":
            top5_boundary_tie,

        "top10_boundary_tie":
            top10_boundary_tie,

        "singleton_strict_RR":
            singleton_strict_rr,

        "singleton_ap_rr_abs_diff":
            singleton_ap_rr_diff,

        "unique_singleton_ap_rr_abs_diff":
            unique_singleton_ap_rr_diff,
    }

    # --------------------------------------------------------
    # Top-K metrics
    # --------------------------------------------------------

    for k in K_VALUES:

        top_k = set(
            ranked_ids[:k]
        )

        correct = len(
            top_k
            & gold
        )

        recall = (
            correct
            / len(gold)
        )

        precision = (
            correct
            / k
        )

        f1 = f1_value(
            precision,
            recall,
        )

        union = (
            len(top_k)
            + len(gold)
            - correct
        )

        jaccard = (
            correct
            / union
            if union > 0
            else 0.0
        )

        result[
            f"Recall@{k}"
        ] = recall

        result[
            f"Precision@{k}"
        ] = precision

        result[
            f"F1@{k}"
        ] = f1

        result[
            f"Jaccard@{k}"
        ] = jaccard

    return result


# ============================================================
# Relation-level evaluation
# ============================================================

def evaluate_relation(
    model,
    data,
    train_valid_tails,
    benchmark_seed: int,
    training_seed: int,
    model_name: str,
    relation_name: str,
    batch_size: int,
):
    relation_id = int(
        data.relation_to_id[
            relation_name
        ]
    )

    queries = (
        preflight.test_query_sets(
            data,
            relation_id,
        )
    )

    sorted_queries = sorted(
        queries.items(),
        key=lambda item: (
            item[0][0],
            item[0][1],
        ),
    )

    device = next(
        model.parameters()
    ).device

    output = {
        protocol: []
        for protocol in (
            preflight.PROTOCOLS
        )
    }

    with torch.no_grad():

        cache = model.encode(
            data
        )

        for start in range(
            0,
            len(sorted_queries),
            batch_size,
        ):

            batch = (
                sorted_queries[
                    start:
                    start + batch_size
                ]
            )

            heads = torch.tensor(
                [
                    key[0]
                    for key, _ in batch
                ],
                dtype=torch.long,
                device=device,
            )

            relations = torch.full(
                (
                    len(batch),
                ),
                relation_id,
                dtype=torch.long,
                device=device,
            )

            score_matrix = (
                model.score_all_tails(
                    heads,
                    relations,
                    cache,
                )
            )

            expected_shape = (
                len(batch),
                data.num_entities,
            )

            if (
                tuple(
                    score_matrix.shape
                )
                != expected_shape
            ):
                raise RuntimeError(
                    f"{model_name}: "
                    f"score shape="
                    f"{tuple(score_matrix.shape)}, "
                    f"expected="
                    f"{expected_shape}"
                )

            for index, (
                (
                    head,
                    relation,
                ),
                gold,
            ) in enumerate(
                batch
            ):

                train_valid_answers = set(
                    train_valid_tails.get(
                        (
                            head,
                            relation,
                        ),
                        set(),
                    )
                )

                if (
                    gold
                    & train_valid_answers
                ):
                    raise RuntimeError(
                        "Gold/train-validation overlap"
                    )

                for protocol_name in (
                    preflight.PROTOCOLS
                ):

                    typed = (
                        protocol_name
                        == "type_constrained"
                    )

                    filtered_scores = (
                        preflight.apply_filter(
                            score_matrix[
                                index
                            ],
                            data,
                            relation,
                            train_valid_answers,
                            typed,
                        )
                    )

                    metrics = (
                        evaluate_query(
                            filtered_scores,
                            set(gold),
                        )
                    )

                    output[
                        protocol_name
                    ].append(
                        {
                            "benchmark_seed":
                                benchmark_seed,

                            "training_seed":
                                training_seed,

                            "model":
                                model_name,

                            "relation":
                                relation_name,

                            "relation_id":
                                relation_id,

                            "protocol":
                                protocol_name,

                            "head_id":
                                head,

                            "gold_size":
                                metrics[
                                    "gold_size"
                                ],

                            "candidate_count":
                                metrics[
                                    "candidate_count"
                                ],

                            "AP":
                                metrics[
                                    "AP"
                                ],

                            "Recall@5":
                                metrics[
                                    "Recall@5"
                                ],

                            "Recall@10":
                                metrics[
                                    "Recall@10"
                                ],

                            "Precision@5":
                                metrics[
                                    "Precision@5"
                                ],

                            "Precision@10":
                                metrics[
                                    "Precision@10"
                                ],

                            "F1@5":
                                metrics[
                                    "F1@5"
                                ],

                            "F1@10":
                                metrics[
                                    "F1@10"
                                ],

                            "Jaccard@5":
                                metrics[
                                    "Jaccard@5"
                                ],

                            "Jaccard@10":
                                metrics[
                                    "Jaccard@10"
                                ],

                            "gold_tied_entities":
                                metrics[
                                    "gold_tied_entities"
                                ],

                            "singleton_gold_tied":
                                metrics[
                                    "singleton_gold_tied"
                                ],

                            "top5_boundary_tie":
                                metrics[
                                    "top5_boundary_tie"
                                ],

                            "top10_boundary_tie":
                                metrics[
                                    "top10_boundary_tie"
                                ],

                            "singleton_strict_RR":
                                metrics[
                                    "singleton_strict_RR"
                                ],

                            "singleton_ap_rr_abs_diff":
                                metrics[
                                    "singleton_ap_rr_abs_diff"
                                ],

                            "unique_singleton_ap_rr_abs_diff":
                                metrics[
                                    "unique_singleton_ap_rr_abs_diff"
                                ],
                        }
                    )

    return output


# ============================================================
# Aggregation
# ============================================================

def mean_metric(
    rows,
    key,
):
    return (
        sum(
            float(row[key])
            for row in rows
        )
        / len(rows)
    )


def aggregate_run(
    rows,
    benchmark_seed,
    training_seed,
    model_name,
    relation_name,
    protocol_name,
):
    if not rows:
        raise RuntimeError(
            "Empty query result"
        )

    test_triples = sum(
        int(row["gold_size"])
        for row in rows
    )

    max_gold_size = max(
        int(row["gold_size"])
        for row in rows
    )

    gold_tie_queries = sum(
        int(row["gold_tied_entities"]) > 0
        for row in rows
    )

    tied_singletons = sum(
        bool(
            row["singleton_gold_tied"]
        )
        for row in rows
    )

    top5_tie_queries = sum(
        bool(
            row["top5_boundary_tie"]
        )
        for row in rows
    )

    top10_tie_queries = sum(
        bool(
            row["top10_boundary_tie"]
        )
        for row in rows
    )

    max_all_singleton_diff = max(
        float(
            row[
                "singleton_ap_rr_abs_diff"
            ]
        )
        for row in rows
    )

    max_unique_singleton_diff = max(
        float(
            row[
                "unique_singleton_ap_rr_abs_diff"
            ]
        )
        for row in rows
    )

    return {
        "benchmark_seed":
            benchmark_seed,

        "training_seed":
            training_seed,

        "model":
            model_name,

        "relation":
            relation_name,

        "protocol":
            protocol_name,

        "query_count":
            len(rows),

        "test_triples":
            test_triples,

        "mean_gold_size":
            test_triples / len(rows),

        "max_gold_size":
            max_gold_size,

        "MAP":
            mean_metric(
                rows,
                "AP",
            ),

        "Recall@5":
            mean_metric(
                rows,
                "Recall@5",
            ),

        "Recall@10":
            mean_metric(
                rows,
                "Recall@10",
            ),

        "Precision@5":
            mean_metric(
                rows,
                "Precision@5",
            ),

        "Precision@10":
            mean_metric(
                rows,
                "Precision@10",
            ),

        "F1@5":
            mean_metric(
                rows,
                "F1@5",
            ),

        "F1@10":
            mean_metric(
                rows,
                "F1@10",
            ),

        "Jaccard@5":
            mean_metric(
                rows,
                "Jaccard@5",
            ),

        "Jaccard@10":
            mean_metric(
                rows,
                "Jaccard@10",
            ),

        "gold_tie_queries":
            gold_tie_queries,

        "tied_singleton_queries":
            tied_singletons,

        "top5_boundary_tie_queries":
            top5_tie_queries,

        "top10_boundary_tie_queries":
            top10_tie_queries,

        "max_all_singleton_ap_rr_abs_diff":
            max_all_singleton_diff,

        "max_unique_singleton_ap_rr_abs_diff":
            max_unique_singleton_diff,

        "pass":
            (
                max_unique_singleton_diff
                == 0.0
            ),
    }


def build_query_map(
    query_rows,
):
    result = {}

    for row in query_rows:

        key = (
            int(
                row[
                    "benchmark_seed"
                ]
            ),
            row[
                "relation"
            ],
        )

        result[
            key
        ] = {
            "test_triples":
                int(
                    row[
                        "test_triples"
                    ]
                ),

            "set_queries":
                int(
                    row[
                        "set_queries"
                    ]
                ),

            "mean_gold":
                float(
                    row[
                        "mean_test_gold_size"
                    ]
                ),

            "max_gold":
                int(
                    row[
                        "max_test_gold_size"
                    ]
                ),
        }

    return result


def validate_run(
    row,
    query_map,
):
    key = (
        int(
            row[
                "benchmark_seed"
            ]
        ),
        row[
            "relation"
        ],
    )

    expected = (
        query_map[
            key
        ]
    )

    if (
        int(
            row[
                "query_count"
            ]
        )
        != expected[
            "set_queries"
        ]
    ):
        raise RuntimeError(
            f"{key}: query count mismatch"
        )

    if (
        int(
            row[
                "test_triples"
            ]
        )
        != expected[
            "test_triples"
        ]
    ):
        raise RuntimeError(
            f"{key}: test triple mismatch"
        )

    if (
        int(
            row[
                "max_gold_size"
            ]
        )
        != expected[
            "max_gold"
        ]
    ):
        raise RuntimeError(
            f"{key}: max gold mismatch"
        )

    if abs(
        float(
            row[
                "mean_gold_size"
            ]
        )
        - expected[
            "mean_gold"
        ]
    ) > 1e-12:
        raise RuntimeError(
            f"{key}: mean gold mismatch"
        )

    # HARD GATE:
    # AP=RR must remain exact for every
    # singleton whose gold score is unique.
    #
    if (
        float(
            row[
                "max_unique_singleton_ap_rr_abs_diff"
            ]
        )
        != 0.0
    ):
        raise RuntimeError(
            f"{key}: AP/RR mismatch "
            "on UNIQUE-score singleton"
        )


# ============================================================
# Checkpoint revalidation
# ============================================================

def audit_all_checkpoints(
    data_root,
    main_root,
    converged_root,
    device,
):
    rows = []

    for benchmark_seed in (
        preflight.BENCHMARK_SEEDS
    ):

        data = load_kg(
            data_root
            / f"seed_{benchmark_seed}"
        )

        preflight.validate_dataset(
            data,
            benchmark_seed,
        )

        for training_seed in (
            preflight.TRAINING_SEEDS
        ):

            for model_name in (
                preflight.MODELS
            ):

                (
                    model,
                    _,
                    audit,
                ) = (
                    preflight.load_checkpoint(
                        main_root,
                        converged_root,
                        benchmark_seed,
                        training_seed,
                        model_name,
                        data,
                        device,
                    )
                )

                preflight.score_probe(
                    model,
                    data,
                )

                audit[
                    "phase2_score_probe_pass"
                ] = True

                rows.append(
                    audit
                )

                print(
                    f"[PASS] "
                    f"benchmark={benchmark_seed} "
                    f"train={training_seed} "
                    f"model={model_name} "
                    f"root="
                    f"{audit['checkpoint_root']} "
                    f"params="
                    f"{audit['parameter_count']}",
                    flush=True,
                )

                del model

    if len(rows) != 40:
        raise RuntimeError(
            f"Checkpoint audit rows="
            f"{len(rows)}, expected=40"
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
        "--main-root",
        default="results/main",
    )

    parser.add_argument(
        "--converged-root",
        default="results/main_converged",
    )

    parser.add_argument(
        "--preflight-root",
        default=(
            "results/set_retrieval_preflight"
        ),
    )

    parser.add_argument(
        "--out",
        default=(
            "results/"
            "set_retrieval_evaluation_v2"
        ),
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    data_root = Path(
        args.data_root
    )

    main_root = Path(
        args.main_root
    )

    converged_root = Path(
        args.converged_root
    )

    preflight_root = Path(
        args.preflight_root
    )

    out_root = Path(
        args.out
    )

    if out_root.exists():

        existing_protocol = (
            out_root
            / "protocol.json"
        )

        if existing_protocol.exists():

            existing = json.loads(
                existing_protocol.read_text(
                    encoding="utf-8"
                )
            )

            if (
                existing.get("pass")
                is True
            ):
                raise RuntimeError(
                    "Completed Phase-2 v2 "
                    "output already exists."
                )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    for temp in (
        out_root.glob("*.tmp")
    ):
        temp.unlink()

    # Deterministic inference.
    torch.set_num_threads(1)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    device = device_from_arg(
        args.device
    )

    if device.type != "cpu":
        raise RuntimeError(
            "Use --device cpu "
            "for deterministic Phase 2."
        )

    print("=" * 78)
    print(
        "SET-RETRIEVAL PHASE 2: "
        "TIE-AWARE INFERENCE-ONLY EVALUATION"
    )
    print("=" * 78)

    print(
        "device:",
        device,
    )

    print(
        "threads:",
        torch.get_num_threads(),
    )

    print(
        "output:",
        out_root,
    )

    print()

    # --------------------------------------------------------
    # 2A-1
    # --------------------------------------------------------

    print("=" * 78)
    print(
        "PHASE 2A-1 - "
        "PHASE-1 ARTIFACT REVALIDATION"
    )
    print("=" * 78)

    phase1 = validate_phase1(
        preflight_root,
        main_root,
        converged_root,
    )

    print(
        "[PASS] Phase-1 artifacts validated."
    )

    # --------------------------------------------------------
    # 2A-2
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "PHASE 2A-2 - "
        "40-CHECKPOINT REVALIDATION"
    )
    print("=" * 78)

    checkpoint_rows = (
        audit_all_checkpoints(
            data_root,
            main_root,
            converged_root,
            device,
        )
    )

    print()
    print(
        "[PASS] All 40 checkpoints validated."
    )

    # --------------------------------------------------------
    # 2B
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "PHASE 2B - "
        "SET-RETRIEVAL EVALUATION"
    )
    print("=" * 78)

    query_map = build_query_map(
        phase1[
            "query_rows"
        ]
    )

    query_metric_rows = []
    run_metric_rows = []

    for benchmark_seed in (
        preflight.BENCHMARK_SEEDS
    ):

        data = load_kg(
            data_root
            / f"seed_{benchmark_seed}"
        )

        preflight.validate_dataset(
            data,
            benchmark_seed,
        )

        (
            current_audit,
            train_valid_tails,
        ) = preflight.audit_queries(
            data,
            benchmark_seed,
        )

        # Dataset-change gate.
        for row in current_audit:

            key = (
                benchmark_seed,
                row[
                    "relation"
                ],
            )

            expected = (
                query_map[
                    key
                ]
            )

            if (
                int(
                    row[
                        "test_triples"
                    ]
                )
                != expected[
                    "test_triples"
                ]
            ):
                raise RuntimeError(
                    f"{key}: dataset changed "
                    "since Phase 1"
                )

            if (
                int(
                    row[
                        "set_queries"
                    ]
                )
                != expected[
                    "set_queries"
                ]
            ):
                raise RuntimeError(
                    f"{key}: queries changed "
                    "since Phase 1"
                )

        for training_seed in (
            preflight.TRAINING_SEEDS
        ):

            for model_name in (
                preflight.MODELS
            ):

                (
                    model,
                    config,
                    _,
                ) = (
                    preflight.load_checkpoint(
                        main_root,
                        converged_root,
                        benchmark_seed,
                        training_seed,
                        model_name,
                        data,
                        device,
                    )
                )

                batch_size = int(
                    config.get(
                        "eval_batch_size",
                        args.batch_size,
                    )
                )

                print(
                    f"[EVAL] "
                    f"benchmark="
                    f"{benchmark_seed} "
                    f"train="
                    f"{training_seed} "
                    f"model="
                    f"{model_name}",
                    flush=True,
                )

                for relation_name in (
                    preflight.TARGET_RELATIONS
                ):

                    protocol_rows = (
                        evaluate_relation(
                            model,
                            data,
                            train_valid_tails,
                            benchmark_seed,
                            training_seed,
                            model_name,
                            relation_name,
                            batch_size,
                        )
                    )

                    for protocol_name in (
                        preflight.PROTOCOLS
                    ):

                        rows = protocol_rows[
                            protocol_name
                        ]

                        aggregate = (
                            aggregate_run(
                                rows,
                                benchmark_seed,
                                training_seed,
                                model_name,
                                relation_name,
                                protocol_name,
                            )
                        )

                        validate_run(
                            aggregate,
                            query_map,
                        )

                        query_metric_rows.extend(
                            rows
                        )

                        run_metric_rows.append(
                            aggregate
                        )

                        print(
                            f"  [PASS] "
                            f"relation="
                            f"{relation_name} "
                            f"protocol="
                            f"{protocol_name} "
                            f"queries="
                            f"{aggregate['query_count']} "
                            f"MAP="
                            f"{aggregate['MAP']:.6f} "
                            f"R@5="
                            f"{aggregate['Recall@5']:.6f} "
                            f"R@10="
                            f"{aggregate['Recall@10']:.6f} "
                            f"gold_ties="
                            f"{aggregate['gold_tie_queries']} "
                            f"tied_singletons="
                            f"{aggregate['tied_singleton_queries']} "
                            f"K5ties="
                            f"{aggregate['top5_boundary_tie_queries']} "
                            f"K10ties="
                            f"{aggregate['top10_boundary_tie_queries']}",
                            flush=True,
                        )

                del model

    # --------------------------------------------------------
    # Final completeness gates
    # --------------------------------------------------------

    if (
        len(run_metric_rows)
        != EXPECTED_RUN_ROWS
    ):
        raise RuntimeError(
            f"run_metrics rows="
            f"{len(run_metric_rows)}, "
            f"expected="
            f"{EXPECTED_RUN_ROWS}"
        )

    expected_query_rows = (
        sum(
            int(
                row[
                    "set_queries"
                ]
            )
            for row in (
                phase1[
                    "query_rows"
                ]
            )
        )
        * len(
            preflight.TRAINING_SEEDS
        )
        * len(
            preflight.MODELS
        )
        * len(
            preflight.PROTOCOLS
        )
    )

    if (
        len(query_metric_rows)
        != expected_query_rows
    ):
        raise RuntimeError(
            f"query_metrics rows="
            f"{len(query_metric_rows)}, "
            f"expected="
            f"{expected_query_rows}"
        )

    expected_run_keys = {
        (
            bseed,
            tseed,
            model,
            relation,
            protocol_name,
        )
        for bseed in preflight.BENCHMARK_SEEDS
        for tseed in preflight.TRAINING_SEEDS
        for model in preflight.MODELS
        for relation in preflight.TARGET_RELATIONS
        for protocol_name in preflight.PROTOCOLS
    }

    actual_run_keys = {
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
            row[
                "relation"
            ],
            row[
                "protocol"
            ],
        )
        for row in run_metric_rows
    }

    if (
        actual_run_keys
        != expected_run_keys
    ):
        raise RuntimeError(
            "Final combination coverage mismatch"
        )

    # HARD metric-consistency gate.
    #
    # Tied singleton queries are excluded from this
    # equality because their ranking conventions differ.
    #
    if any(
        float(
            row[
                "max_unique_singleton_ap_rr_abs_diff"
            ]
        )
        != 0.0
        for row in run_metric_rows
    ):
        raise RuntimeError(
            "AP/RR mismatch exists "
            "for unique-score singleton"
        )

    tie_summary = {
        "gold_tie_queries":
            sum(
                int(
                    row[
                        "gold_tie_queries"
                    ]
                )
                for row in (
                    run_metric_rows
                )
            ),

        "tied_singleton_queries":
            sum(
                int(
                    row[
                        "tied_singleton_queries"
                    ]
                )
                for row in (
                    run_metric_rows
                )
            ),

        "top5_boundary_tie_queries":
            sum(
                int(
                    row[
                        "top5_boundary_tie_queries"
                    ]
                )
                for row in (
                    run_metric_rows
                )
            ),

        "top10_boundary_tie_queries":
            sum(
                int(
                    row[
                        "top10_boundary_tie_queries"
                    ]
                )
                for row in (
                    run_metric_rows
                )
            ),
    }

    # --------------------------------------------------------
    # Final atomic outputs
    # --------------------------------------------------------

    protocol = {
        "phase":
            "set_retrieval_evaluation",

        "version":
            "tie-aware-v2",

        "pass":
            True,

        "training_performed":
            False,

        "statistical_tests_performed":
            False,

        "device":
            "cpu",

        "torch_num_threads":
            torch.get_num_threads(),

        "benchmark_seeds":
            preflight.BENCHMARK_SEEDS,

        "training_seeds":
            preflight.TRAINING_SEEDS,

        "models":
            preflight.MODELS,

        "target_relations":
            preflight.TARGET_RELATIONS,

        "protocols":
            preflight.PROTOCOLS,

        "primary_metric":
            "MAP",

        "secondary_metrics": [
            "Recall@5",
            "Recall@10",
        ],

        "diagnostic_metrics": [
            "Precision@5",
            "Precision@10",
            "F1@5",
            "F1@10",
            "Jaccard@5",
            "Jaccard@10",
        ],

        "gold_definition":
            (
                "For each tail query (h,r,?), "
                "the gold set contains all "
                "held-out test tails for that "
                "(head, relation) pair."
            ),

        "candidate_filter":
            (
                "Known train/validation answers "
                "are filtered. Held-out test "
                "gold answers remain eligible."
            ),

        "tie_policy":
            (
                "Candidates are ranked by "
                "descending score with ascending "
                "entity ID as a deterministic "
                "secondary key for exact ties. "
                "Gold-score ties and top-K "
                "boundary ties are explicitly "
                "reported. AP=RR equality is "
                "enforced exactly for singleton "
                "queries only when the gold score "
                "is unique, because the legacy "
                "link-prediction evaluator uses "
                "strict-greater optimistic rank "
                "for exact ties."
            ),

        "model_roots": {
            "R-GCN":
                str(main_root),

            "ComplEx":
                str(converged_root),

            "CE-RGCN":
                str(converged_root),

            "CE-RGCN-B":
                str(converged_root),
        },

        "preflight_root":
            str(preflight_root),

        "run_metric_rows":
            len(run_metric_rows),

        "query_metric_rows":
            len(query_metric_rows),

        "expected_run_metric_rows":
            EXPECTED_RUN_ROWS,

        "expected_query_metric_rows":
            expected_query_rows,

        "tie_summary":
            tie_summary,
    }

    write_csv_atomic(
        out_root
        / "checkpoint_audit.csv",
        checkpoint_rows,
    )

    write_csv_atomic(
        out_root
        / "query_metrics.csv",
        query_metric_rows,
    )

    write_csv_atomic(
        out_root
        / "run_metrics.csv",
        run_metric_rows,
    )

    write_json_atomic(
        out_root
        / "protocol.json",
        protocol,
    )

    print()
    print("=" * 78)
    print(
        "SET-RETRIEVAL PHASE 2 PASSED"
    )
    print("=" * 78)

    print(
        "No model training was performed."
    )

    print(
        "No statistical tests were "
        "performed in this phase."
    )

    print(
        "Tie diagnostics were recorded "
        "explicitly."
    )

    print()
    print("Final rows:")

    print(
        "  checkpoint_audit.csv =",
        len(checkpoint_rows),
    )

    print(
        "  run_metrics.csv       =",
        len(run_metric_rows),
    )

    print(
        "  query_metrics.csv     =",
        len(query_metric_rows),
    )

    print()
    print("Tie summary:")

    for key, value in (
        tie_summary.items()
    ):
        print(
            f"  {key} = {value}"
        )

    print()
    print("Outputs:")

    print(
        out_root
        / "checkpoint_audit.csv"
    )

    print(
        out_root
        / "run_metrics.csv"
    )

    print(
        out_root
        / "query_metrics.csv"
    )

    print(
        out_root
        / "protocol.json"
    )


if __name__ == "__main__":
    main()
