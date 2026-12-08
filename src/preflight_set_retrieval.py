from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

from engine import device_from_arg
from kgdata import load_kg
from models import build_model


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]

MODELS = [
    "ComplEx",
    "R-GCN",
    "CE-RGCN",
    "CE-RGCN-B",
]

TARGET_RELATIONS = [
    "hasParticipant",
    "usesEquipment",
]

PROTOCOLS = [
    "unconstrained",
    "type_constrained",
]

EXPECTED = {
    "entities": 1923,
    "relations": 23,
    "train": 10059,
    "valid": 1257,
    "test": 1257,
    "encoder_edges": 20118,
}

EXPECTED_RELATIONS = {
    "hasParticipant": {
        "id": 8,
        "family": "N-to-N",
        "domain": "Engagement",
        "range": "Unit",
    },
    "usesEquipment": {
        "id": 9,
        "family": "N-to-N",
        "domain": "Unit",
        "range": "Equipment",
    },
}

EXPECTED_PARAMS = {
    "ComplEx": 498176,
    "R-GCN": 774756,
    "CE-RGCN": 6658560,
    "CE-RGCN-B": 1678560,
}

CORE_METRIC_KEYS = [
    "unconstrained",
    "type_constrained",
    "parameters",
    "training",
    "evaluation",
    "run",
]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2),
        encoding="utf-8",
    )


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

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
            extrasaction="raise",
        )
        writer.writeheader()
        writer.writerows(rows)


def canonical_json(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
    )


def build_tail_sets(triples: torch.Tensor):
    result = defaultdict(set)

    for h, r, t in triples.tolist():
        result[(int(h), int(r))].add(int(t))

    return result


def test_query_sets(data, relation_id: int):
    result = defaultdict(set)

    for h, r, t in data.test.tolist():
        h = int(h)
        r = int(r)
        t = int(t)

        if r == relation_id:
            result[(h, r)].add(t)

    return dict(result)


def validate_dataset(data, benchmark_seed: int):
    checks = {
        "entities": data.num_entities,
        "relations": data.num_relations,
        "train": len(data.train),
        "valid": len(data.valid),
        "test": len(data.test),
        "encoder_edges": len(data.enc_edge_src),
    }

    for key, actual in checks.items():
        expected = EXPECTED[key]

        if int(actual) != int(expected):
            raise RuntimeError(
                f"benchmark={benchmark_seed}: "
                f"{key}={actual}, expected={expected}"
            )

    if not (
        len(data.enc_edge_src)
        == len(data.enc_edge_rel)
        == len(data.enc_edge_dst)
    ):
        raise RuntimeError(
            f"benchmark={benchmark_seed}: "
            "encoder edge-array lengths differ"
        )

    if len(data.enc_edge_src) != 2 * len(data.train):
        raise RuntimeError(
            f"benchmark={benchmark_seed}: "
            "encoder_edges != 2 * train"
        )

    for relation_name, expected in EXPECTED_RELATIONS.items():

        if relation_name not in data.relation_to_id:
            raise RuntimeError(
                f"benchmark={benchmark_seed}: "
                f"missing relation {relation_name}"
            )

        relation_id = int(
            data.relation_to_id[relation_name]
        )

        if relation_id != expected["id"]:
            raise RuntimeError(
                f"benchmark={benchmark_seed}: "
                f"{relation_name} relation_id={relation_id}, "
                f"expected={expected['id']}"
            )

        if (
            data.relation_family[relation_id]
            != expected["family"]
        ):
            raise RuntimeError(
                f"benchmark={benchmark_seed}: "
                f"{relation_name} family mismatch"
            )

        if (
            data.relation_domain[relation_id]
            != expected["domain"]
        ):
            raise RuntimeError(
                f"benchmark={benchmark_seed}: "
                f"{relation_name} domain mismatch"
            )

        if (
            data.relation_range[relation_id]
            != expected["range"]
        ):
            raise RuntimeError(
                f"benchmark={benchmark_seed}: "
                f"{relation_name} range mismatch"
            )


def audit_queries(data, benchmark_seed: int):
    train_valid = torch.cat(
        [data.train, data.valid],
        dim=0,
    )

    train_valid_tails = build_tail_sets(
        train_valid
    )

    rows = []

    for relation_name in TARGET_RELATIONS:

        relation_id = int(
            data.relation_to_id[relation_name]
        )

        queries = test_query_sets(
            data,
            relation_id,
        )

        if not queries:
            raise RuntimeError(
                f"benchmark={benchmark_seed}: "
                f"no test queries for {relation_name}"
            )

        test_triples = int(
            (
                data.test[:, 1]
                == relation_id
            )
            .sum()
            .item()
        )

        cardinalities = [
            len(gold)
            for gold in queries.values()
        ]

        if sum(cardinalities) != test_triples:
            raise RuntimeError(
                f"benchmark={benchmark_seed}, "
                f"relation={relation_name}: "
                "gold cardinality != test triple count"
            )

        overlap_count = 0
        filter_mismatch_count = 0
        invalid_gold_type_count = 0
        invalid_candidate_pool_count = 0
        full_graph_sizes = []

        for (h, r), gold in queries.items():

            train_valid_answers = set(
                train_valid_tails.get(
                    (h, r),
                    set(),
                )
            )

            overlap_count += len(
                gold & train_valid_answers
            )

            all_true = set(
                data.all_true_tails[(h, r)]
            )

            # all_true = train + validation + test.
            # Therefore, after removing ALL test gold
            # answers, the remaining filter set must be
            # exactly train+validation.
            if (
                all_true - gold
            ) != train_valid_answers:
                filter_mismatch_count += 1

            type_mask = (
                data.tail_type_masks[r]
            )

            invalid_gold_type_count += sum(
                not bool(type_mask[t].item())
                for t in gold
            )

            unconstrained_candidates = (
                data.num_entities
                - len(train_valid_answers)
            )

            typed_candidates = int(
                type_mask.sum().item()
            ) - sum(
                bool(type_mask[e].item())
                for e in train_valid_answers
            )

            if (
                unconstrained_candidates < len(gold)
                or typed_candidates < len(gold)
            ):
                invalid_candidate_pool_count += 1

            full_graph_sizes.append(
                len(all_true)
            )

        if overlap_count:
            raise RuntimeError(
                f"benchmark={benchmark_seed}, "
                f"relation={relation_name}: "
                f"{overlap_count} test answers overlap "
                "train/validation"
            )

        if filter_mismatch_count:
            raise RuntimeError(
                f"benchmark={benchmark_seed}, "
                f"relation={relation_name}: "
                f"{filter_mismatch_count} filtering mismatches"
            )

        if invalid_gold_type_count:
            raise RuntimeError(
                f"benchmark={benchmark_seed}, "
                f"relation={relation_name}: "
                f"{invalid_gold_type_count} gold answers "
                "violate type mask"
            )

        if invalid_candidate_pool_count:
            raise RuntimeError(
                f"benchmark={benchmark_seed}, "
                f"relation={relation_name}: "
                f"{invalid_candidate_pool_count} invalid "
                "candidate pools"
            )

        singleton_count = sum(
            c == 1
            for c in cardinalities
        )

        multi_count = sum(
            c > 1
            for c in cardinalities
        )

        rows.append(
            {
                "benchmark_seed": benchmark_seed,
                "relation": relation_name,
                "relation_id": relation_id,
                "test_triples": test_triples,
                "set_queries": len(queries),
                "singleton_queries": singleton_count,
                "multi_answer_queries": multi_count,
                "multi_answer_fraction": (
                    multi_count / len(queries)
                ),
                "mean_test_gold_size": (
                    sum(cardinalities)
                    / len(cardinalities)
                ),
                "max_test_gold_size": max(cardinalities),
                "mean_full_graph_answers_for_test_queries": (
                    sum(full_graph_sizes)
                    / len(full_graph_sizes)
                ),
                "max_full_graph_answers_for_test_queries": (
                    max(full_graph_sizes)
                ),
                "train_validation_gold_overlap": overlap_count,
                "filter_set_mismatches": filter_mismatch_count,
                "invalid_gold_type_count": (
                    invalid_gold_type_count
                ),
                "invalid_candidate_pool_count": (
                    invalid_candidate_pool_count
                ),
                "pass": True,
            }
        )

    return rows, train_valid_tails


def root_for_model(
    model_name: str,
    main_root: Path,
    converged_root: Path,
):
    # R-GCN did not require convergence rerun.
    if model_name == "R-GCN":
        return main_root

    # ComplEx and both CE variants use the
    # convergence-corrected checkpoints.
    return converged_root


def checkpoint_paths(
    selected_root: Path,
    benchmark_seed: int,
    training_seed: int,
    model_name: str,
):
    model_root = (
        selected_root
        / f"benchmark_{benchmark_seed}"
        / f"train_{training_seed}"
        / model_name
    )

    return (
        model_root / "checkpoint.pt",
        model_root / "metrics.json",
        model_root / "config.json",
    )


def compare_core_metrics(
    checkpoint_metrics,
    metrics_json,
    metrics_path: Path,
):
    for key in CORE_METRIC_KEYS:

        if key not in checkpoint_metrics:
            raise RuntimeError(
                f"{metrics_path}: "
                f"checkpoint key {key!r} missing"
            )

        if key not in metrics_json:
            raise RuntimeError(
                f"{metrics_path}: "
                f"metrics.json key {key!r} missing"
            )

        if canonical_json(
            checkpoint_metrics[key]
        ) != canonical_json(
            metrics_json[key]
        ):
            raise RuntimeError(
                f"{metrics_path}: "
                f"checkpoint and metrics.json "
                f"differ at {key!r}"
            )


def load_checkpoint(
    main_root: Path,
    converged_root: Path,
    benchmark_seed: int,
    training_seed: int,
    model_name: str,
    data,
    device,
):
    selected_root = root_for_model(
        model_name,
        main_root,
        converged_root,
    )

    (
        checkpoint_path,
        metrics_path,
        config_path,
    ) = checkpoint_paths(
        selected_root,
        benchmark_seed,
        training_seed,
        model_name,
    )

    for path in (
        checkpoint_path,
        metrics_path,
        config_path,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if (
        "state_dict" not in checkpoint
        or "config" not in checkpoint
    ):
        raise RuntimeError(
            f"{checkpoint_path}: "
            "invalid checkpoint structure"
        )

    checkpoint_config = dict(
        checkpoint["config"]
    )

    file_config = load_json(
        config_path
    )

    if canonical_json(
        checkpoint_config
    ) != canonical_json(
        file_config
    ):
        raise RuntimeError(
            f"{checkpoint_path}: "
            "checkpoint config != config.json"
        )

    metrics = load_json(
        metrics_path
    )

    checkpoint_metrics = (
        checkpoint
        .get("extra", {})
        .get("metrics")
    )

    if checkpoint_metrics is None:
        raise RuntimeError(
            f"{checkpoint_path}: "
            "checkpoint extra.metrics missing"
        )

    # CE metrics.json may contain diagnostic fields
    # written after checkpoint creation. Therefore
    # compare the complete core experiment tree only.
    compare_core_metrics(
        checkpoint_metrics,
        metrics,
        metrics_path,
    )

    run_metadata = metrics.get(
        "run",
        {},
    )

    if (
        run_metadata.get("model")
        != model_name
    ):
        raise RuntimeError(
            f"{metrics_path}: "
            f"stored model="
            f"{run_metadata.get('model')!r}, "
            f"expected={model_name!r}"
        )

    if int(
        run_metadata.get(
            "training_seed",
            -1,
        )
    ) != training_seed:
        raise RuntimeError(
            f"{metrics_path}: "
            "stored training seed mismatch"
        )

    model = build_model(
        model_name,
        data.num_entities,
        data.num_relations,
        checkpoint_config,
    ).to(device)

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    nonfinite_parameter_count = 0

    for parameter in model.parameters():
        nonfinite_parameter_count += int(
            (
                ~torch.isfinite(parameter)
            )
            .sum()
            .item()
        )

    if nonfinite_parameter_count:
        raise RuntimeError(
            f"{checkpoint_path}: "
            f"{nonfinite_parameter_count} "
            "non-finite parameters"
        )

    parameter_count = int(
        model.parameter_count()
    )

    expected_parameter_count = (
        EXPECTED_PARAMS[model_name]
    )

    if (
        parameter_count
        != expected_parameter_count
    ):
        raise RuntimeError(
            f"{checkpoint_path}: "
            f"parameter_count="
            f"{parameter_count}, "
            f"expected="
            f"{expected_parameter_count}"
        )

    if (
        "parameters" in metrics
        and int(metrics["parameters"])
        != parameter_count
    ):
        raise RuntimeError(
            f"{metrics_path}: "
            "stored parameter count mismatch"
        )

    return (
        model,
        checkpoint_config,
        {
            "benchmark_seed": benchmark_seed,
            "training_seed": training_seed,
            "model": model_name,
            "checkpoint_root": str(selected_root),
            "checkpoint": str(checkpoint_path),
            "config_match": True,
            "checkpoint_core_metrics_match": True,
            "stored_model_match": True,
            "stored_training_seed_match": True,
            "parameter_count": parameter_count,
            "expected_parameter_count": (
                expected_parameter_count
            ),
            "nonfinite_parameter_count": (
                nonfinite_parameter_count
            ),
            "pass": True,
        },
    )


def score_probe(model, data):
    probes = []

    for relation_name in TARGET_RELATIONS:

        relation_id = int(
            data.relation_to_id[
                relation_name
            ]
        )

        selected = data.test[
            data.test[:, 1]
            == relation_id
        ]

        if len(selected) == 0:
            raise RuntimeError(
                f"No test triples "
                f"for {relation_name}"
            )

        probes.append(
            selected[0]
        )

    triples = torch.stack(
        probes
    ).to(
        next(
            model.parameters()
        ).device
    )

    with torch.no_grad():

        cache = model.encode(data)

        scores = (
            model.score_all_tails(
                triples[:, 0],
                triples[:, 1],
                cache,
            )
        )

        gold_scores = scores[
            torch.arange(
                len(triples),
                device=triples.device,
            ),
            triples[:, 2],
        ]

    expected_shape = (
        len(triples),
        data.num_entities,
    )

    if (
        tuple(scores.shape)
        != expected_shape
    ):
        raise RuntimeError(
            f"score_all_tails shape="
            f"{tuple(scores.shape)}, "
            f"expected={expected_shape}"
        )

    if not bool(
        torch.isfinite(
            gold_scores
        )
        .all()
        .item()
    ):
        raise RuntimeError(
            "Checkpoint score probe "
            "produced non-finite gold score"
        )


def apply_filter(
    scores: torch.Tensor,
    data,
    relation_id: int,
    train_valid_answers,
    type_constrained: bool,
):
    filtered = scores.clone()

    if type_constrained:

        type_mask = (
            data.tail_type_masks[
                relation_id
            ]
            .to(
                filtered.device
            )
        )

        filtered = (
            filtered.masked_fill(
                ~type_mask,
                float("-inf"),
            )
        )

    if train_valid_answers:

        filter_ids = torch.tensor(
            sorted(
                train_valid_answers
            ),
            dtype=torch.long,
            device=filtered.device,
        )

        filtered[
            filter_ids
        ] = float("-inf")

    return filtered


def singleton_consistency(
    model,
    data,
    train_valid_tails,
    relation_name: str,
    protocol: str,
    batch_size: int,
):
    relation_id = int(
        data.relation_to_id[
            relation_name
        ]
    )

    queries = test_query_sets(
        data,
        relation_id,
    )

    singleton_queries = [
        (
            h,
            r,
            next(iter(gold)),
        )
        for (
            h,
            r,
        ), gold in sorted(
            queries.items()
        )
        if len(gold) == 1
    ]

    if not singleton_queries:
        raise RuntimeError(
            f"No singleton queries "
            f"for {relation_name}"
        )

    type_constrained = (
        protocol
        == "type_constrained"
    )

    device = next(
        model.parameters()
    ).device

    filter_mismatch_count = 0
    rank_mismatch_count = 0
    nonfinite_gold_count = 0
    exact_tie_query_count = 0
    max_abs_ap_rr_diff = 0.0
    processed_queries = 0

    with torch.no_grad():

        cache = model.encode(
            data
        )

        for start in range(
            0,
            len(singleton_queries),
            batch_size,
        ):
            batch = (
                singleton_queries[
                    start:
                    start + batch_size
                ]
            )

            heads = torch.tensor(
                [
                    q[0]
                    for q in batch
                ],
                dtype=torch.long,
                device=device,
            )

            relations = torch.tensor(
                [
                    q[1]
                    for q in batch
                ],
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

            for index, (
                head,
                relation,
                tail,
            ) in enumerate(batch):

                train_valid_answers = set(
                    train_valid_tails.get(
                        (
                            head,
                            relation,
                        ),
                        set(),
                    )
                )

                # Existing engine filtering for a
                # singleton held-out test query.
                engine_filter = (
                    set(
                        data.all_true_tails[
                            (
                                head,
                                relation,
                            )
                        ]
                    )
                    - {
                        tail
                    }
                )

                if (
                    engine_filter
                    != train_valid_answers
                ):
                    filter_mismatch_count += 1
                    continue

                set_scores = apply_filter(
                    score_matrix[index],
                    data,
                    relation,
                    train_valid_answers,
                    type_constrained,
                )

                engine_scores = apply_filter(
                    score_matrix[index],
                    data,
                    relation,
                    engine_filter,
                    type_constrained,
                )

                set_target = (
                    set_scores[tail]
                )

                engine_target = (
                    engine_scores[tail]
                )

                if (
                    not bool(
                        torch.isfinite(
                            set_target
                        ).item()
                    )
                    or not bool(
                        torch.isfinite(
                            engine_target
                        ).item()
                    )
                ):
                    nonfinite_gold_count += 1
                    continue

                set_rank = (
                    1
                    + int(
                        (
                            set_scores
                            > set_target
                        )
                        .sum()
                        .item()
                    )
                )

                engine_rank = (
                    1
                    + int(
                        (
                            engine_scores
                            > engine_target
                        )
                        .sum()
                        .item()
                    )
                )

                if (
                    set_rank
                    != engine_rank
                ):
                    rank_mismatch_count += 1

                average_precision = (
                    1.0
                    / set_rank
                )

                reciprocal_rank = (
                    1.0
                    / engine_rank
                )

                max_abs_ap_rr_diff = max(
                    max_abs_ap_rr_diff,
                    abs(
                        average_precision
                        - reciprocal_rank
                    ),
                )

                finite_candidates = (
                    torch.isfinite(
                        set_scores
                    )
                )

                exact_ties = int(
                    (
                        finite_candidates
                        & (
                            set_scores
                            == set_target
                        )
                    )
                    .sum()
                    .item()
                )

                if exact_ties > 1:
                    exact_tie_query_count += 1

                processed_queries += 1

    passed = (
        filter_mismatch_count == 0
        and rank_mismatch_count == 0
        and nonfinite_gold_count == 0
        and max_abs_ap_rr_diff == 0.0
    )

    return {
        "relation": relation_name,
        "protocol": protocol,
        "singleton_queries": (
            len(singleton_queries)
        ),
        "processed_queries": (
            processed_queries
        ),
        "filter_mask_mismatch_count": (
            filter_mismatch_count
        ),
        "rank_mismatch_count": (
            rank_mismatch_count
        ),
        "nonfinite_gold_score_count": (
            nonfinite_gold_count
        ),
        "exact_gold_tie_query_count": (
            exact_tie_query_count
        ),
        "max_abs_ap_rr_diff": (
            max_abs_ap_rr_diff
        ),
        "tolerance": 0.0,
        "pass": passed,
    }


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
        "--out",
        default=(
            "results/"
            "set_retrieval_preflight"
        ),
    )

    parser.add_argument(
        "--device",
        default="auto",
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

    out_root = Path(
        args.out
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = device_from_arg(
        args.device
    )

    print("=" * 78)
    print(
        "SET-RETRIEVAL PHASE 1: "
        "PREFLIGHT / PRECHECK"
    )
    print("=" * 78)

    print("device:", device)
    print("data root:", data_root)
    print("R-GCN root:", main_root)
    print(
        "ComplEx/CE root:",
        converged_root,
    )
    print("models:", MODELS)
    print(
        "relations:",
        TARGET_RELATIONS,
    )
    print()

    query_rows = []
    checkpoint_rows = []
    consistency_rows = []

    data_cache = {}
    train_valid_cache = {}

    print("=" * 78)
    print(
        "PHASE 1A - "
        "DATA / QUERY / GOLD-SET AUDIT"
    )
    print("=" * 78)

    for benchmark_seed in (
        BENCHMARK_SEEDS
    ):

        data = load_kg(
            data_root
            / f"seed_{benchmark_seed}"
        )

        validate_dataset(
            data,
            benchmark_seed,
        )

        (
            rows,
            train_valid_tails,
        ) = audit_queries(
            data,
            benchmark_seed,
        )

        data_cache[
            benchmark_seed
        ] = data

        train_valid_cache[
            benchmark_seed
        ] = train_valid_tails

        query_rows.extend(
            rows
        )

        for row in rows:
            print(
                f"[PASS] "
                f"benchmark="
                f"{benchmark_seed} "
                f"relation="
                f"{row['relation']} "
                f"triples="
                f"{row['test_triples']} "
                f"queries="
                f"{row['set_queries']} "
                f"singletons="
                f"{row['singleton_queries']} "
                f"multi="
                f"{row['multi_answer_queries']} "
                f"mean_gold="
                f"{row['mean_test_gold_size']:.4f} "
                f"max_gold="
                f"{row['max_test_gold_size']}",
                flush=True,
            )

    write_csv(
        out_root
        / "query_audit.csv",
        query_rows,
    )

    print()
    print(
        "DATA / QUERY / "
        "GOLD-SET AUDIT PASSED"
    )

    print()
    print("=" * 78)
    print(
        "PHASE 1B - "
        "CHECKPOINT / METADATA AUDIT"
    )
    print("=" * 78)

    for benchmark_seed in (
        BENCHMARK_SEEDS
    ):

        data = data_cache[
            benchmark_seed
        ]

        for training_seed in (
            TRAINING_SEEDS
        ):

            for model_name in (
                MODELS
            ):

                (
                    model,
                    _,
                    row,
                ) = load_checkpoint(
                    main_root,
                    converged_root,
                    benchmark_seed,
                    training_seed,
                    model_name,
                    data,
                    device,
                )

                score_probe(
                    model,
                    data,
                )

                row[
                    "score_probe_pass"
                ] = True

                checkpoint_rows.append(
                    row
                )

                write_csv(
                    out_root
                    / "checkpoint_audit.csv",
                    checkpoint_rows,
                )

                print(
                    f"[PASS] "
                    f"benchmark="
                    f"{benchmark_seed} "
                    f"train="
                    f"{training_seed} "
                    f"model="
                    f"{model_name} "
                    f"root="
                    f"{row['checkpoint_root']} "
                    f"params="
                    f"{row['parameter_count']}",
                    flush=True,
                )

                del model

                if (
                    device.type
                    == "cuda"
                ):
                    torch.cuda.empty_cache()

    print()
    print(
        "CHECKPOINT / METADATA "
        "AUDIT PASSED"
    )

    print()
    print("=" * 78)
    print(
        "PHASE 1C - "
        "SINGLETON AP = RR CONSISTENCY"
    )
    print("=" * 78)

    for benchmark_seed in (
        BENCHMARK_SEEDS
    ):

        data = data_cache[
            benchmark_seed
        ]

        train_valid_tails = (
            train_valid_cache[
                benchmark_seed
            ]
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
                ) = load_checkpoint(
                    main_root,
                    converged_root,
                    benchmark_seed,
                    training_seed,
                    model_name,
                    data,
                    device,
                )

                batch_size = int(
                    config.get(
                        "eval_batch_size",
                        args.batch_size,
                    )
                )

                for relation_name in (
                    TARGET_RELATIONS
                ):

                    for protocol in (
                        PROTOCOLS
                    ):

                        result = (
                            singleton_consistency(
                                model,
                                data,
                                train_valid_tails,
                                relation_name,
                                protocol,
                                batch_size,
                            )
                        )

                        row = {
                            "benchmark_seed":
                                benchmark_seed,

                            "training_seed":
                                training_seed,

                            "model":
                                model_name,

                            **result,
                        }

                        consistency_rows.append(
                            row
                        )

                        write_csv(
                            out_root
                            / "metric_consistency.csv",
                            consistency_rows,
                        )

                        if not result[
                            "pass"
                        ]:
                            raise RuntimeError(
                                "Singleton AP=RR "
                                "consistency FAILED: "
                                f"benchmark="
                                f"{benchmark_seed}, "
                                f"train="
                                f"{training_seed}, "
                                f"model="
                                f"{model_name}, "
                                f"relation="
                                f"{relation_name}, "
                                f"protocol="
                                f"{protocol}"
                            )

                        print(
                            f"[PASS] "
                            f"benchmark="
                            f"{benchmark_seed} "
                            f"train="
                            f"{training_seed} "
                            f"model="
                            f"{model_name} "
                            f"relation="
                            f"{relation_name} "
                            f"protocol="
                            f"{protocol} "
                            f"singletons="
                            f"{result['singleton_queries']} "
                            f"max|AP-RR|="
                            f"{result['max_abs_ap_rr_diff']:.3e} "
                            f"ties="
                            f"{result['exact_gold_tie_query_count']}",
                            flush=True,
                        )

                del model

                if (
                    device.type
                    == "cuda"
                ):
                    torch.cuda.empty_cache()

    save_json(
        out_root
        / "protocol.json",
        {
            "phase":
                "set_retrieval_preflight",

            "benchmark_seeds":
                BENCHMARK_SEEDS,

            "training_seeds":
                TRAINING_SEEDS,

            "models":
                MODELS,

            "target_relations":
                TARGET_RELATIONS,

            "protocols":
                PROTOCOLS,

            "data_root":
                str(data_root),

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

            "gold_definition":
                (
                    "All held-out test tails "
                    "sharing the same "
                    "(head, relation) query."
                ),

            "candidate_filter":
                (
                    "Known train/validation "
                    "answers for the same "
                    "(head, relation) are "
                    "removed; every held-out "
                    "test gold answer remains "
                    "eligible."
                ),

            "type_constrained_rule":
                (
                    "Apply the ontology-derived "
                    "relation-range type mask "
                    "before ranking."
                ),

            "singleton_consistency_rule":
                (
                    "For singleton held-out "
                    "test-gold queries, "
                    "set-retrieval AP must "
                    "equal reciprocal rank "
                    "under the same score vector, "
                    "filtering set, type mask, "
                    "and strict-greater rank rule."
                ),

            "actual_set_retrieval_metrics_computed":
                False,

            "training_performed":
                False,

            "pass":
                True,
        },
    )

    print()
    print("=" * 78)
    print(
        "SET-RETRIEVAL "
        "PREFLIGHT PASSED"
    )
    print("=" * 78)

    print(
        "No set-retrieval MAP/Recall "
        "results were computed."
    )

    print(
        "No model training was performed."
    )

    print()
    print(
        "Expected output rows:"
    )

    print(
        "  query_audit.csv        = 10"
    )

    print(
        "  checkpoint_audit.csv   = 40"
    )

    print(
        "  metric_consistency.csv = 160"
    )

    print()
    print("Outputs:")

    print(
        out_root
        / "query_audit.csv"
    )

    print(
        out_root
        / "checkpoint_audit.csv"
    )

    print(
        out_root
        / "metric_consistency.csv"
    )

    print(
        out_root
        / "protocol.json"
    )


if __name__ == "__main__":
    main()
