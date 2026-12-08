from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch

from kgdata import KGData, load_kg


# ============================================================
# Experimental protocol
# ============================================================

BENCHMARK_SEEDS = [
    101,
    211,
    307,
    401,
    503,
]

PERTURBATION_SEEDS = [
    9101,
    9203,
    9307,
]

# Value = retained fraction
DROP_CONDITIONS = {
    "drop_25": 0.75,
    "drop_50": 0.50,
    "drop_75": 0.25,
}

REWIRE_TARGET_CHANGED_FRACTION = 0.90
REWIRE_MINIMUM_CHANGED_FRACTION = 0.80

REWIRE_MAX_ATTEMPT_MULTIPLIER = 500


# ============================================================
# Basic I/O
# ============================================================

def save_json(
    path: Path,
    obj,
):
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


def write_csv(
    path: Path,
    rows: List[dict],
):
    """
    Write heterogeneous dictionaries safely.

    Field names are constructed from the union of all keys
    in first-occurrence order. Missing values are written
    as empty cells.

    This avoids DictWriter failures when, for example,
    nested_drop_ok exists only for dropout rows.
    """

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
        for key in row.keys():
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

        for row in rows:
            writer.writerow(row)


def tensor_to_triple_set(
    triples: torch.Tensor,
) -> Set[Tuple[int, int, int]]:

    return {
        (
            int(h),
            int(r),
            int(t),
        )
        for h, r, t
        in triples.tolist()
    }


# ============================================================
# Entity-type validation
# ============================================================

def matches_type(
    entity_type: str,
    entity_subtype: str,
    required: str,
) -> bool:

    if required == "Event":
        return entity_type == "Event"

    return (
        entity_type == required
        or entity_subtype == required
    )


def count_domain_range_violations(
    triples: torch.Tensor,
    data: KGData,
) -> int:

    violations = 0

    for h, r, t in triples.tolist():

        h = int(h)
        r = int(r)
        t = int(t)

        domain = data.relation_domain[r]
        range_ = data.relation_range[r]

        head_ok = matches_type(
            data.entity_type[h],
            data.entity_subtype[h],
            domain,
        )

        tail_ok = matches_type(
            data.entity_type[t],
            data.entity_subtype[t],
            range_,
        )

        if not (
            head_ok
            and tail_ok
        ):
            violations += 1

    return violations


# ============================================================
# Encoder graph construction
# ============================================================

def build_encoder_edges(
    forward_triples: torch.Tensor,
    num_relations: int,
):
    """
    Reproduce kgdata.py encoder graph generation.

    For every training triple

        (h, r, t)

    create

        h --r--> t
        t --(r + m)--> h

    where m is the number of original relations.
    """

    forward = (
        forward_triples
        .detach()
        .cpu()
        .long()
    )

    if forward.ndim != 2:
        raise ValueError(
            "forward_triples must be rank 2."
        )

    if forward.shape[1] != 3:
        raise ValueError(
            "forward_triples must have shape [N, 3]."
        )

    n = int(
        forward.shape[0]
    )

    if n == 0:

        empty = torch.empty(
            0,
            dtype=torch.long,
        )

        return (
            empty.clone(),
            empty.clone(),
            empty.clone(),
        )

    src = torch.empty(
        2 * n,
        dtype=torch.long,
    )

    rel = torch.empty(
        2 * n,
        dtype=torch.long,
    )

    dst = torch.empty(
        2 * n,
        dtype=torch.long,
    )

    h = forward[:, 0]
    r = forward[:, 1]
    t = forward[:, 2]

    # Forward edge
    src[0::2] = h
    rel[0::2] = r
    dst[0::2] = t

    # Inverse encoder edge
    src[1::2] = t
    rel[1::2] = (
        r + num_relations
    )
    dst[1::2] = h

    return (
        src,
        rel,
        dst,
    )


def inverse_pairing_ok(
    forward: torch.Tensor,
    src: torch.Tensor,
    rel: torch.Tensor,
    dst: torch.Tensor,
    num_relations: int,
) -> bool:

    if len(src) != (
        2 * len(forward)
    ):
        return False

    if len(forward) == 0:

        return bool(
            len(src) == 0
            and len(rel) == 0
            and len(dst) == 0
        )

    forward = (
        forward
        .detach()
        .cpu()
        .long()
    )

    h = forward[:, 0]
    r = forward[:, 1]
    t = forward[:, 2]

    return bool(
        torch.equal(
            src[0::2],
            h,
        )
        and torch.equal(
            rel[0::2],
            r,
        )
        and torch.equal(
            dst[0::2],
            t,
        )
        and torch.equal(
            src[1::2],
            t,
        )
        and torch.equal(
            rel[1::2],
            r + num_relations,
        )
        and torch.equal(
            dst[1::2],
            h,
        )
    )


# ============================================================
# Relation statistics
# ============================================================

def relation_counts(
    triples: torch.Tensor,
) -> Dict[int, int]:

    counts = Counter()

    for _, r, _ in triples.tolist():
        counts[int(r)] += 1

    return dict(counts)


def relation_degree_signature(
    triples: torch.Tensor,
):
    """
    Relation-specific directed degree signature.

    out_degree[r][h]
    in_degree[r][t]
    """

    out_degree = defaultdict(
        Counter
    )

    in_degree = defaultdict(
        Counter
    )

    for h, r, t in triples.tolist():

        h = int(h)
        r = int(r)
        t = int(t)

        out_degree[r][h] += 1
        in_degree[r][t] += 1

    return (
        out_degree,
        in_degree,
    )


def degree_signature_equal(
    original: torch.Tensor,
    perturbed: torch.Tensor,
) -> bool:

    (
        original_out,
        original_in,
    ) = relation_degree_signature(
        original
    )

    (
        perturbed_out,
        perturbed_in,
    ) = relation_degree_signature(
        perturbed
    )

    relation_ids = (
        set(original_out.keys())
        | set(original_in.keys())
        | set(perturbed_out.keys())
        | set(perturbed_in.keys())
    )

    for r in relation_ids:

        if (
            original_out[r]
            != perturbed_out[r]
        ):
            return False

        if (
            original_in[r]
            != perturbed_in[r]
        ):
            return False

    return True


# ============================================================
# Nested edge-drop perturbation
# ============================================================

def build_nested_drops(
    train: torch.Tensor,
    rng: random.Random,
) -> Dict[str, torch.Tensor]:
    """
    Relation-stratified nested edge dropout.

    One random ordering is generated for each relation.

    This guarantees

        Drop75 subset Drop50 subset Drop25 subset Original

    where:

        Drop25 retains ~75%
        Drop50 retains ~50%
        Drop75 retains ~25%

    At least one edge is retained for every relation that
    appears in the original training graph.
    """

    groups = defaultdict(list)

    for index, (
        _,
        r,
        _,
    ) in enumerate(
        train.tolist()
    ):

        groups[
            int(r)
        ].append(
            index
        )

    shuffled = {}

    for r, indices in (
        groups.items()
    ):

        order = list(
            indices
        )

        rng.shuffle(
            order
        )

        shuffled[r] = order

    selected_by_condition = {}

    for (
        condition,
        keep_fraction,
    ) in DROP_CONDITIONS.items():

        selected = []

        for r in sorted(
            shuffled.keys()
        ):

            relation_indices = (
                shuffled[r]
            )

            n = len(
                relation_indices
            )

            keep = int(
                round(
                    n
                    * keep_fraction
                )
            )

            if n > 0:

                keep = max(
                    1,
                    keep,
                )

            keep = min(
                keep,
                n,
            )

            selected.extend(
                relation_indices[
                    :keep
                ]
            )

        selected.sort()

        selected_by_condition[
            condition
        ] = selected

    result = {}

    for (
        condition,
        indices,
    ) in selected_by_condition.items():

        index_tensor = torch.tensor(
            indices,
            dtype=torch.long,
        )

        result[
            condition
        ] = (
            train[
                index_tensor
            ]
            .clone()
            .cpu()
        )

    # --------------------------------------------------------
    # Explicit nesting check
    # --------------------------------------------------------

    original = tensor_to_triple_set(
        train
    )

    drop25 = tensor_to_triple_set(
        result[
            "drop_25"
        ]
    )

    drop50 = tensor_to_triple_set(
        result[
            "drop_50"
        ]
    )

    drop75 = tensor_to_triple_set(
        result[
            "drop_75"
        ]
    )

    if not (
        drop75
        <= drop50
        <= drop25
        <= original
    ):

        raise RuntimeError(
            "Nested dropout invariant failed."
        )

    return result


# ============================================================
# Degree-preserving rewiring
# ============================================================

def build_all_true_by_relation(
    data: KGData,
):
    """
    Known true directed pairs grouped by original relation.
    Includes train + validation + test.
    """

    all_true = defaultdict(set)

    for split in [
        data.train,
        data.valid,
        data.test,
    ]:

        for h, r, t in (
            split.tolist()
        ):

            all_true[
                int(r)
            ].add(
                (
                    int(h),
                    int(t),
                )
            )

    return all_true


def degree_preserving_rewire(
    train: torch.Tensor,
    data: KGData,
    rng: random.Random,
):
    """
    Relation-wise directed double-edge swaps.

    Given:

        (h1, r, t1)
        (h2, r, t2)

    propose:

        (h1, r, t2)
        (h2, r, t1)

    This preserves for every relation:

        - edge count
        - head/out-degree
        - tail/in-degree

    Rejected if a proposed edge:

        - is already a known true triple in train/valid/test
        - is a duplicate
        - creates a new self-loop

    The relation label is never changed.
    """

    working = [
        [
            int(h),
            int(r),
            int(t),
        ]
        for h, r, t
        in train.tolist()
    ]

    relation_positions = defaultdict(
        list
    )

    for index, (
        _,
        r,
        _,
    ) in enumerate(
        working
    ):

        relation_positions[
            r
        ].append(
            index
        )

    all_true_by_relation = (
        build_all_true_by_relation(
            data
        )
    )

    diagnostics = []

    for r in sorted(
        relation_positions.keys()
    ):

        positions = (
            relation_positions[r]
        )

        original_pairs = {
            (
                working[i][0],
                working[i][2],
            )
            for i
            in positions
        }

        current_pairs = set(
            original_pairs
        )

        # Existing self loops are left unchanged.
        swappable_positions = [
            i
            for i
            in positions
            if (
                working[i][0]
                != working[i][2]
            )
        ]

        changed_positions = set()

        accepted_swaps = 0
        attempts = 0

        target_changed = int(
            math.ceil(
                REWIRE_TARGET_CHANGED_FRACTION
                * len(
                    swappable_positions
                )
            )
        )

        max_attempts = max(
            1000,
            REWIRE_MAX_ATTEMPT_MULTIPLIER
            * max(
                len(positions),
                1,
            ),
        )

        if (
            len(
                swappable_positions
            )
            >= 2
        ):

            while (
                len(
                    changed_positions
                )
                < target_changed
                and attempts
                < max_attempts
            ):

                attempts += 1

                i, j = rng.sample(
                    swappable_positions,
                    2,
                )

                h1, _, t1 = (
                    working[i]
                )

                h2, _, t2 = (
                    working[j]
                )

                # Same head or same tail gives no useful swap.
                if (
                    h1 == h2
                    or t1 == t2
                ):
                    continue

                new1 = (
                    h1,
                    t2,
                )

                new2 = (
                    h2,
                    t1,
                )

                # Do not create new self loops.
                if (
                    new1[0]
                    == new1[1]
                    or new2[0]
                    == new2[1]
                ):
                    continue

                forbidden = (
                    all_true_by_relation[r]
                )

                # Do not create any known true triple.
                if (
                    new1 in forbidden
                    or new2 in forbidden
                ):
                    continue

                occupied = (
                    current_pairs
                    - {
                        (
                            h1,
                            t1,
                        ),
                        (
                            h2,
                            t2,
                        ),
                    }
                )

                # Do not create duplicates.
                if (
                    new1 == new2
                    or new1 in occupied
                    or new2 in occupied
                ):
                    continue

                current_pairs.remove(
                    (
                        h1,
                        t1,
                    )
                )

                current_pairs.remove(
                    (
                        h2,
                        t2,
                    )
                )

                current_pairs.add(
                    new1
                )

                current_pairs.add(
                    new2
                )

                working[i] = [
                    new1[0],
                    r,
                    new1[1],
                ]

                working[j] = [
                    new2[0],
                    r,
                    new2[1],
                ]

                changed_positions.add(
                    i
                )

                changed_positions.add(
                    j
                )

                accepted_swaps += 1

        changed_fraction = (
            len(
                changed_positions
            )
            / max(
                len(
                    swappable_positions
                ),
                1,
            )
        )

        diagnostics.append(
            {
                "relation_id":
                    r,

                "relation_name":
                    data.id_to_relation[r],

                "original_edges":
                    len(
                        positions
                    ),

                "swappable_edges":
                    len(
                        swappable_positions
                    ),

                "changed_positions":
                    len(
                        changed_positions
                    ),

                "changed_fraction":
                    changed_fraction,

                "accepted_swaps":
                    accepted_swaps,

                "attempts":
                    attempts,
            }
        )

    rewired = torch.tensor(
        working,
        dtype=torch.long,
    )

    return (
        rewired,
        diagnostics,
    )


# ============================================================
# Topology validation
# ============================================================

def validate_topology(
    condition: str,
    forward: torch.Tensor,
    data: KGData,
    original_train: torch.Tensor,
):
    original_set = tensor_to_triple_set(
        original_train
    )

    forward_set = tensor_to_triple_set(
        forward
    )

    valid_set = tensor_to_triple_set(
        data.valid
    )

    test_set = tensor_to_triple_set(
        data.test
    )

    all_true_set = (
        original_set
        | valid_set
        | test_set
    )

    (
        src,
        rel,
        dst,
    ) = build_encoder_edges(
        forward,
        data.num_relations,
    )

    duplicate_count = int(
        len(forward)
        - len(
            forward_set
        )
    )

    valid_test_overlap = (
        forward_set
        & (
            valid_set
            | test_set
        )
    )

    synthetic = (
        forward_set
        - original_set
    )

    synthetic_true_overlap = (
        synthetic
        & all_true_set
    )

    domain_range_violations = (
        count_domain_range_violations(
            forward,
            data,
        )
    )

    original_relation_counts = (
        relation_counts(
            original_train
        )
    )

    current_relation_counts = (
        relation_counts(
            forward
        )
    )

    relation_support_preserved = (
        set(
            original_relation_counts.keys()
        )
        == set(
            current_relation_counts.keys()
        )
    )

    relation_counts_equal = (
        original_relation_counts
        == current_relation_counts
    )

    if (
        len(forward)
        == len(
            original_train
        )
    ):

        degree_preserved = (
            degree_signature_equal(
                original_train,
                forward,
            )
        )

    else:

        degree_preserved = False

    inverse_ok = (
        inverse_pairing_ok(
            forward,
            src,
            rel,
            dst,
            data.num_relations,
        )
    )

    original_encoder_exact = False

    if condition == "original":

        original_encoder_exact = bool(
            torch.equal(
                src,
                data.enc_edge_src,
            )
            and torch.equal(
                rel,
                data.enc_edge_rel,
            )
            and torch.equal(
                dst,
                data.enc_edge_dst,
            )
        )

    if len(
        original_train
    ) > 0:

        retained_fraction = (
            len(forward)
            / len(
                original_train
            )
        )

    else:

        retained_fraction = 0.0

    intersection = (
        forward_set
        & original_set
    )

    if len(
        original_set
    ) > 0:

        changed_fraction = (
            1.0
            - (
                len(
                    intersection
                )
                / len(
                    original_set
                )
            )
        )

    else:

        changed_fraction = 0.0

    subset_of_original = (
        forward_set
        <= original_set
    )

    common_ok = bool(
        duplicate_count == 0
        and len(
            valid_test_overlap
        ) == 0
        and domain_range_violations == 0
        and inverse_ok
    )

    # --------------------------------------------------------
    # Condition-specific requirements
    # --------------------------------------------------------

    if condition == "original":

        passed = bool(
            common_ok
            and len(forward)
            == len(
                original_train
            )
            and forward_set
            == original_set
            and relation_counts_equal
            and degree_preserved
            and original_encoder_exact
        )

    elif condition.startswith(
        "drop_"
    ):

        passed = bool(
            common_ok
            and subset_of_original
            and relation_support_preserved
            and len(
                synthetic
            ) == 0
        )

    elif condition == "rewired":

        passed = bool(
            common_ok
            and len(forward)
            == len(
                original_train
            )
            and relation_counts_equal
            and relation_support_preserved
            and degree_preserved
            and len(
                synthetic_true_overlap
            ) == 0
            and changed_fraction
            >= REWIRE_MINIMUM_CHANGED_FRACTION
        )

    elif condition == "neighbor_off":

        passed = bool(
            len(forward) == 0
            and len(src) == 0
            and len(rel) == 0
            and len(dst) == 0
            and inverse_ok
        )

    else:

        raise ValueError(
            f"Unknown topology condition: "
            f"{condition}"
        )

    return {
        "condition":
            condition,

        "forward_edges":
            int(
                len(forward)
            ),

        "encoder_edges":
            int(
                len(src)
            ),

        "retained_fraction":
            float(
                retained_fraction
            ),

        "changed_fraction":
            float(
                changed_fraction
            ),

        "duplicate_forward_edges":
            duplicate_count,

        "valid_test_overlap":
            int(
                len(
                    valid_test_overlap
                )
            ),

        "synthetic_edges":
            int(
                len(
                    synthetic
                )
            ),

        "synthetic_true_overlap":
            int(
                len(
                    synthetic_true_overlap
                )
            ),

        "domain_range_violations":
            int(
                domain_range_violations
            ),

        "relation_support_preserved":
            bool(
                relation_support_preserved
            ),

        "relation_counts_equal_original":
            bool(
                relation_counts_equal
            ),

        "relation_degree_preserved":
            bool(
                degree_preserved
            ),

        "inverse_encoder_pairing_ok":
            bool(
                inverse_ok
            ),

        "original_encoder_exact":
            bool(
                original_encoder_exact
            ),

        "pass":
            bool(
                passed
            ),

        "enc_edge_src":
            src,

        "enc_edge_rel":
            rel,

        "enc_edge_dst":
            dst,
    }


# ============================================================
# Persist topology artifacts
# ============================================================

def save_topology_artifact(
    output_dir: Path,
    benchmark_seed: int,
    perturbation_seed,
    condition: str,
    forward: torch.Tensor,
    validation: dict,
):
    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact = {
        "version":
            2,

        "benchmark_seed":
            benchmark_seed,

        "perturbation_seed":
            perturbation_seed,

        "condition":
            condition,

        "forward_triples":
            forward.clone().cpu(),

        "enc_edge_src":
            validation[
                "enc_edge_src"
            ].clone().cpu(),

        "enc_edge_rel":
            validation[
                "enc_edge_rel"
            ].clone().cpu(),

        "enc_edge_dst":
            validation[
                "enc_edge_dst"
            ].clone().cpu(),
    }

    torch.save(
        artifact,
        output_dir
        / "topology.pt",
    )

    metadata = {
        key: value
        for key, value
        in validation.items()
        if key not in {
            "enc_edge_src",
            "enc_edge_rel",
            "enc_edge_dst",
        }
    }

    metadata[
        "benchmark_seed"
    ] = benchmark_seed

    metadata[
        "perturbation_seed"
    ] = perturbation_seed

    save_json(
        output_dir
        / "metadata.json",
        metadata,
    )


# ============================================================
# Summary-row helper
# ============================================================

def make_summary_row(
    benchmark_seed: int,
    perturbation_seed,
    validation: dict,
    nested_drop_ok="",
):
    row = {
        "benchmark_seed":
            benchmark_seed,

        "perturbation_seed":
            (
                ""
                if perturbation_seed is None
                else perturbation_seed
            ),
    }

    for key, value in (
        validation.items()
    ):

        if key in {
            "enc_edge_src",
            "enc_edge_rel",
            "enc_edge_dst",
        }:
            continue

        row[key] = value

    # Always include this field so the CSV schema is explicit.
    row[
        "nested_drop_ok"
    ] = nested_drop_ok

    return row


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
        "--out",
        default=(
            "results/topology_preflight"
        ),
    )

    args = parser.parse_args()

    out_root = Path(
        args.out
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_rows = []
    rewire_rows = []
    failures = []

    print("=" * 76)

    print(
        "TOPOLOGY PERTURBATION GENERATION PREFLIGHT"
    )

    print("=" * 76)

    print(
        "Benchmark seeds:",
        BENCHMARK_SEEDS,
    )

    print(
        "Perturbation seeds:",
        PERTURBATION_SEEDS,
    )

    print()

    for benchmark_seed in (
        BENCHMARK_SEEDS
    ):

        print("=" * 76)

        print(
            f"benchmark_seed="
            f"{benchmark_seed}"
        )

        print("=" * 76)

        data = load_kg(
            Path(
                args.data_root
            )
            / f"seed_{benchmark_seed}"
        )

        train = (
            data.train
            .clone()
            .cpu()
        )

        # ====================================================
        # ORIGINAL
        # ====================================================

        original_validation = (
            validate_topology(
                "original",
                train,
                data,
                train,
            )
        )

        save_topology_artifact(
            out_root
            / f"seed_{benchmark_seed}"
            / "original",
            benchmark_seed,
            None,
            "original",
            train,
            original_validation,
        )

        summary_rows.append(
            make_summary_row(
                benchmark_seed,
                None,
                original_validation,
            )
        )

        status = (
            "PASS"
            if original_validation[
                "pass"
            ]
            else "FAIL"
        )

        print(
            f"original     "
            f"{status} "
            f"forward="
            f"{len(train)} "
            f"encoder="
            f"{2 * len(train)}"
        )

        if not original_validation[
            "pass"
        ]:

            failures.append(
                (
                    benchmark_seed,
                    None,
                    "original",
                )
            )

        # ====================================================
        # NEIGHBOR OFF
        # ====================================================

        empty_forward = torch.empty(
            (
                0,
                3,
            ),
            dtype=torch.long,
        )

        neighbor_off_validation = (
            validate_topology(
                "neighbor_off",
                empty_forward,
                data,
                train,
            )
        )

        save_topology_artifact(
            out_root
            / f"seed_{benchmark_seed}"
            / "neighbor_off",
            benchmark_seed,
            None,
            "neighbor_off",
            empty_forward,
            neighbor_off_validation,
        )

        summary_rows.append(
            make_summary_row(
                benchmark_seed,
                None,
                neighbor_off_validation,
            )
        )

        status = (
            "PASS"
            if neighbor_off_validation[
                "pass"
            ]
            else "FAIL"
        )

        print(
            f"neighbor_off "
            f"{status}"
        )

        if not neighbor_off_validation[
            "pass"
        ]:

            failures.append(
                (
                    benchmark_seed,
                    None,
                    "neighbor_off",
                )
            )

        # ====================================================
        # RANDOM PERTURBATIONS
        # ====================================================

        for perturbation_seed in (
            PERTURBATION_SEEDS
        ):

            combined_seed = (
                perturbation_seed
                * 1_000_003
                + benchmark_seed
            )

            # ------------------------------------------------
            # Nested edge-drop conditions
            # ------------------------------------------------

            drop_rng = random.Random(
                combined_seed
                + 101
            )

            drop_graphs = (
                build_nested_drops(
                    train,
                    drop_rng,
                )
            )

            train_set = (
                tensor_to_triple_set(
                    train
                )
            )

            drop25_set = (
                tensor_to_triple_set(
                    drop_graphs[
                        "drop_25"
                    ]
                )
            )

            drop50_set = (
                tensor_to_triple_set(
                    drop_graphs[
                        "drop_50"
                    ]
                )
            )

            drop75_set = (
                tensor_to_triple_set(
                    drop_graphs[
                        "drop_75"
                    ]
                )
            )

            nested_drop_ok = bool(
                drop75_set
                <= drop50_set
                <= drop25_set
                <= train_set
            )

            if not nested_drop_ok:

                raise RuntimeError(
                    "Nested dropout invariant "
                    "failed unexpectedly."
                )

            for condition in [
                "drop_25",
                "drop_50",
                "drop_75",
            ]:

                forward = (
                    drop_graphs[
                        condition
                    ]
                )

                validation = (
                    validate_topology(
                        condition,
                        forward,
                        data,
                        train,
                    )
                )

                save_topology_artifact(
                    out_root
                    / f"seed_{benchmark_seed}"
                    / (
                        "perturb_"
                        f"{perturbation_seed}"
                    )
                    / condition,
                    benchmark_seed,
                    perturbation_seed,
                    condition,
                    forward,
                    validation,
                )

                summary_rows.append(
                    make_summary_row(
                        benchmark_seed,
                        perturbation_seed,
                        validation,
                        nested_drop_ok,
                    )
                )

                status = (
                    "PASS"
                    if validation[
                        "pass"
                    ]
                    else "FAIL"
                )

                print(
                    f"{condition:12s} "
                    f"pseed="
                    f"{perturbation_seed} "
                    f"{status} "
                    f"retained="
                    f"{validation['retained_fraction']:.4f}"
                )

                if not validation[
                    "pass"
                ]:

                    failures.append(
                        (
                            benchmark_seed,
                            perturbation_seed,
                            condition,
                        )
                    )

            # ------------------------------------------------
            # Degree-preserving rewiring
            # ------------------------------------------------

            rewire_rng = random.Random(
                combined_seed
                + 997
            )

            (
                rewired,
                diagnostics,
            ) = degree_preserving_rewire(
                train,
                data,
                rewire_rng,
            )

            rewire_validation = (
                validate_topology(
                    "rewired",
                    rewired,
                    data,
                    train,
                )
            )

            save_topology_artifact(
                out_root
                / f"seed_{benchmark_seed}"
                / (
                    "perturb_"
                    f"{perturbation_seed}"
                )
                / "rewired",
                benchmark_seed,
                perturbation_seed,
                "rewired",
                rewired,
                rewire_validation,
            )

            summary_rows.append(
                make_summary_row(
                    benchmark_seed,
                    perturbation_seed,
                    rewire_validation,
                )
            )

            for diagnostic in (
                diagnostics
            ):

                rewire_rows.append(
                    {
                        "benchmark_seed":
                            benchmark_seed,

                        "perturbation_seed":
                            perturbation_seed,

                        **diagnostic,
                    }
                )

            status = (
                "PASS"
                if rewire_validation[
                    "pass"
                ]
                else "FAIL"
            )

            print(
                f"{'rewired':12s} "
                f"pseed="
                f"{perturbation_seed} "
                f"{status} "
                f"changed="
                f"{rewire_validation['changed_fraction']:.4f} "
                f"degree_preserved="
                f"{rewire_validation['relation_degree_preserved']}"
            )

            if not rewire_validation[
                "pass"
            ]:

                failures.append(
                    (
                        benchmark_seed,
                        perturbation_seed,
                        "rewired",
                    )
                )

        print()

    # ========================================================
    # Write final validation outputs
    # ========================================================

    write_csv(
        out_root
        / "summary.csv",
        summary_rows,
    )

    write_csv(
        out_root
        / "rewire_relation_diagnostics.csv",
        rewire_rows,
    )

    report = {
        "version":
            2,

        "benchmark_seeds":
            BENCHMARK_SEEDS,

        "perturbation_seeds":
            PERTURBATION_SEEDS,

        "drop_conditions":
            DROP_CONDITIONS,

        "drop_design":
            (
                "Relation-stratified nested edge retention. "
                "At least one edge per represented relation "
                "is retained."
            ),

        "rewire_design":
            (
                "Relation-wise directed double-edge swaps "
                "preserving relation-specific in-degree "
                "and out-degree."
            ),

        "rewire_target_changed_fraction":
            REWIRE_TARGET_CHANGED_FRACTION,

        "rewire_minimum_changed_fraction":
            REWIRE_MINIMUM_CHANGED_FRACTION,

        "known_true_edges_forbidden_in_rewiring":
            True,

        "validation_and_test_edges_forbidden_in_rewiring":
            True,

        "new_self_loops_forbidden":
            True,

        "forward_inverse_encoder_pairing":
            True,

        "nested_dropout":
            True,

        "all_pass":
            len(
                failures
            ) == 0,

        "failures":
            [
                list(x)
                for x
                in failures
            ],

        "summary_rows":
            len(
                summary_rows
            ),

        "rewire_relation_rows":
            len(
                rewire_rows
            ),
    }

    save_json(
        out_root
        / "preflight_report.json",
        report,
    )

    print("=" * 76)

    if failures:

        print(
            "TOPOLOGY PREFLIGHT FAILED"
        )

        print()

        print(
            "Failures:"
        )

        for failure in failures:

            print(
                "  ",
                failure,
            )

        print()

        print(
            "Review:"
        )

        print(
            out_root
            / "summary.csv"
        )

        raise SystemExit(1)

    print(
        "TOPOLOGY PREFLIGHT PASSED"
    )

    print()

    print(
        "Summary:"
    )

    print(
        out_root
        / "summary.csv"
    )

    print()

    print(
        "Rewiring diagnostics:"
    )

    print(
        out_root
        / "rewire_relation_diagnostics.csv"
    )

    print()

    print(
        "Preflight report:"
    )

    print(
        out_root
        / "preflight_report.json"
    )

    print("=" * 76)


if __name__ == "__main__":
    main()
