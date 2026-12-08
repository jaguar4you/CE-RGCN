from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
from torch_geometric.data import Data


EXPECTED_COUNTS = {
    "entities": 1923,
    "relations": 23,
    "train": 10059,
    "validation": 1257,
    "test": 1257,
}

REQUIRED_SPLIT_COLUMNS = {
    "head",
    "relation",
    "tail",
    "family",
}


@dataclass
class BKGNBFBundle:
    root: Path

    train_data: Data
    valid_data: Data
    test_data: Data
    filtered_data: Data

    entity_to_id: Dict[str, int]
    relation_to_id: Dict[str, int]

    id_to_entity: List[str]
    id_to_relation: List[str]

    # Original IDs appearing in relations.tsv.
    # These are retained only for provenance.
    source_relation_ids: List[int]

    relation_family: List[str]
    valid_family: List[str]
    test_family: List[str]

    num_base_relations: int
    num_model_relations: int


def _read_tsv(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t",
        )

        if reader.fieldnames is None:
            raise RuntimeError(
                f"{path}: missing TSV header"
            )

        rows = list(reader)

        return (
            rows,
            list(reader.fieldnames),
        )


def load_bkg_for_nbfnet(
    seed_dir: str | Path,
) -> BKGNBFBundle:

    root = Path(
        seed_dir
    ).resolve()

    # ============================================================
    # Entities
    # ============================================================

    entity_rows, entity_fields = _read_tsv(
        root / "entities.tsv"
    )

    if "entity" not in entity_fields:
        raise RuntimeError(
            "entities.tsv is missing "
            "the 'entity' column"
        )

    id_to_entity = [
        row["entity"]
        for row in entity_rows
    ]

    if len(id_to_entity) != EXPECTED_COUNTS["entities"]:
        raise RuntimeError(
            f"entity count={len(id_to_entity)}, "
            f"expected={EXPECTED_COUNTS['entities']}"
        )

    if len(set(id_to_entity)) != len(id_to_entity):
        raise RuntimeError(
            "Duplicate entity names detected"
        )

    entity_to_id = {
        name: index
        for index, name
        in enumerate(id_to_entity)
    }

    # ============================================================
    # Relations
    #
    # IMPORTANT:
    # relations.tsv source IDs are used ONLY to establish the
    # canonical relation ordering.
    #
    # This mirrors the existing kgdata.py implementation:
    #
    #   relations = sorted(relations, key=lambda r: int(r['id']))
    #   id_to_relation = [r['relation'] for r in relations]
    #   relation_to_id = {r: i for i, r in enumerate(id_to_relation)}
    #
    # Therefore the source IDs do NOT have to be 0..22.
    # ============================================================

    relation_rows, relation_fields = _read_tsv(
        root / "relations.tsv"
    )

    required_relation_columns = {
        "id",
        "relation",
        "family",
    }

    missing = (
        required_relation_columns
        - set(relation_fields)
    )

    if missing:
        raise RuntimeError(
            "relations.tsv missing columns: "
            f"{sorted(missing)}"
        )

    if len(relation_rows) != EXPECTED_COUNTS["relations"]:
        raise RuntimeError(
            f"relation count={len(relation_rows)}, "
            f"expected={EXPECTED_COUNTS['relations']}"
        )

    try:
        relation_rows = sorted(
            relation_rows,
            key=lambda row: int(row["id"]),
        )

    except ValueError as exc:
        raise RuntimeError(
            "relations.tsv contains a non-integer "
            "relation ID"
        ) from exc

    source_relation_ids = [
        int(row["id"])
        for row in relation_rows
    ]

    if (
        len(set(source_relation_ids))
        != len(source_relation_ids)
    ):
        raise RuntimeError(
            "Duplicate source relation IDs detected"
        )

    id_to_relation = [
        row["relation"]
        for row in relation_rows
    ]

    if len(set(id_to_relation)) != len(id_to_relation):
        raise RuntimeError(
            "Duplicate relation names detected"
        )

    # Internal contiguous IDs for all experiments.
    relation_to_id = {
        name: index
        for index, name
        in enumerate(id_to_relation)
    }

    relation_family = [
        row["family"]
        for row in relation_rows
    ]

    num_base_relations = len(
        id_to_relation
    )

    num_model_relations = (
        2 * num_base_relations
    )

    # ============================================================
    # Train / validation / test
    # ============================================================

    split_triplets = {}
    split_families = {}

    for split_name in (
        "train",
        "validation",
        "test",
    ):

        split_path = (
            root
            / f"{split_name}.tsv"
        )

        rows, fields = _read_tsv(
            split_path
        )

        missing = (
            REQUIRED_SPLIT_COLUMNS
            - set(fields)
        )

        if missing:
            raise RuntimeError(
                f"{split_path}: missing columns "
                f"{sorted(missing)}"
            )

        expected_count = (
            EXPECTED_COUNTS[
                split_name
            ]
        )

        if len(rows) != expected_count:
            raise RuntimeError(
                f"{split_name} rows={len(rows)}, "
                f"expected={expected_count}"
            )

        triples = []
        families = []

        for row_index, row in enumerate(
            rows
        ):

            h_name = row["head"]
            r_name = row["relation"]
            t_name = row["tail"]

            if h_name not in entity_to_id:
                raise RuntimeError(
                    f"{split_name} row "
                    f"{row_index}: "
                    f"unknown head '{h_name}'"
                )

            if t_name not in entity_to_id:
                raise RuntimeError(
                    f"{split_name} row "
                    f"{row_index}: "
                    f"unknown tail '{t_name}'"
                )

            if r_name not in relation_to_id:
                raise RuntimeError(
                    f"{split_name} row "
                    f"{row_index}: "
                    f"unknown relation '{r_name}'"
                )

            h = entity_to_id[
                h_name
            ]

            r = relation_to_id[
                r_name
            ]

            t = entity_to_id[
                t_name
            ]

            expected_family = (
                relation_family[r]
            )

            actual_family = (
                row["family"]
            )

            if actual_family != expected_family:
                raise RuntimeError(
                    f"{split_name} row "
                    f"{row_index}: "
                    f"family mismatch for "
                    f"relation '{r_name}': "
                    f"'{actual_family}' != "
                    f"'{expected_family}'"
                )

            # NBFNet-PyG target convention:
            # [head, tail, relation]
            triples.append(
                (
                    h,
                    t,
                    r,
                )
            )

            families.append(
                actual_family
            )

        split_triplets[
            split_name
        ] = torch.tensor(
            triples,
            dtype=torch.long,
        )

        split_families[
            split_name
        ] = families

    train = split_triplets[
        "train"
    ]

    valid = split_triplets[
        "validation"
    ]

    test = split_triplets[
        "test"
    ]

    num_nodes = len(
        id_to_entity
    )

    # ============================================================
    # Training coverage checks
    # ============================================================

    train_entities = set(
        train[
            :,
            0
        ].tolist()
    )

    train_entities.update(
        train[
            :,
            1
        ].tolist()
    )

    if len(train_entities) != num_nodes:
        raise RuntimeError(
            "Training entity coverage mismatch: "
            f"{len(train_entities)}/{num_nodes}"
        )

    train_relation_ids = set(
        train[
            :,
            2
        ].tolist()
    )

    expected_relation_ids = set(
        range(
            num_base_relations
        )
    )

    if train_relation_ids != expected_relation_ids:

        missing_relations = sorted(
            expected_relation_ids
            - train_relation_ids
        )

        raise RuntimeError(
            "Training relation coverage "
            "is incomplete. "
            f"Missing internal relation IDs: "
            f"{missing_relations}"
        )

    # ============================================================
    # NBFNet fact graph
    #
    # Train triples:
    #   h --r--> t
    #
    # Inverse:
    #   t --(r + R)--> h
    #
    # where R = 23.
    # ============================================================

    train_edge_index = (
        train[
            :,
            :2
        ]
        .t()
        .contiguous()
    )

    train_edge_type = (
        train[
            :,
            2
        ]
        .contiguous()
    )

    inverse_edge_index = (
        train_edge_index
        .flip(0)
        .contiguous()
    )

    inverse_edge_type = (
        train_edge_type
        + num_base_relations
    )

    fact_edge_index = torch.cat(
        [
            train_edge_index,
            inverse_edge_index,
        ],
        dim=1,
    )

    fact_edge_type = torch.cat(
        [
            train_edge_type,
            inverse_edge_type,
        ],
        dim=0,
    )

    # ============================================================
    # Split-specific target data
    # ============================================================

    def make_split_data(
        triples: torch.Tensor,
    ) -> Data:

        return Data(
            edge_index=(
                fact_edge_index
            ),

            edge_type=(
                fact_edge_type
            ),

            num_nodes=(
                num_nodes
            ),

            target_edge_index=(
                triples[
                    :,
                    :2
                ]
                .t()
                .contiguous()
            ),

            target_edge_type=(
                triples[
                    :,
                    2
                ]
                .contiguous()
            ),
        )

    train_data = make_split_data(
        train
    )

    valid_data = make_split_data(
        valid
    )

    test_data = make_split_data(
        test
    )

    # ============================================================
    # Filter graph
    #
    # All known true triples:
    # train + validation + test
    #
    # Original relation IDs only (0..22 internal IDs).
    # ============================================================

    all_true = torch.cat(
        [
            train,
            valid,
            test,
        ],
        dim=0,
    )

    filtered_data = Data(
        edge_index=(
            all_true[
                :,
                :2
            ]
            .t()
            .contiguous()
        ),

        edge_type=(
            all_true[
                :,
                2
            ]
            .contiguous()
        ),

        num_nodes=(
            num_nodes
        ),
    )

    # ============================================================
    # Final integrity checks
    # ============================================================

    expected_fact_edges = (
        2
        * EXPECTED_COUNTS[
            "train"
        ]
    )

    actual_fact_edges = int(
        fact_edge_index
        .shape[1]
    )

    if actual_fact_edges != expected_fact_edges:
        raise RuntimeError(
            "Unexpected fact graph edge count: "
            f"{actual_fact_edges} != "
            f"{expected_fact_edges}"
        )

    minimum_fact_relation = int(
        fact_edge_type
        .min()
    )

    maximum_fact_relation = int(
        fact_edge_type
        .max()
    )

    if minimum_fact_relation != 0:
        raise RuntimeError(
            "Fact graph relation IDs "
            f"start at {minimum_fact_relation}, "
            "expected 0"
        )

    if (
        maximum_fact_relation
        != num_model_relations - 1
    ):
        raise RuntimeError(
            "Fact graph inverse relation "
            "IDs are incomplete: "
            f"max={maximum_fact_relation}, "
            f"expected="
            f"{num_model_relations - 1}"
        )

    minimum_filter_relation = int(
        filtered_data
        .edge_type
        .min()
    )

    maximum_filter_relation = int(
        filtered_data
        .edge_type
        .max()
    )

    if minimum_filter_relation != 0:
        raise RuntimeError(
            "Filter graph relation IDs "
            f"start at "
            f"{minimum_filter_relation}"
        )

    if (
        maximum_filter_relation
        != num_base_relations - 1
    ):
        raise RuntimeError(
            "Filter graph relation IDs "
            "are incomplete: "
            f"max={maximum_filter_relation}, "
            f"expected="
            f"{num_base_relations - 1}"
        )

    return BKGNBFBundle(
        root=root,

        train_data=(
            train_data
        ),

        valid_data=(
            valid_data
        ),

        test_data=(
            test_data
        ),

        filtered_data=(
            filtered_data
        ),

        entity_to_id=(
            entity_to_id
        ),

        relation_to_id=(
            relation_to_id
        ),

        id_to_entity=(
            id_to_entity
        ),

        id_to_relation=(
            id_to_relation
        ),

        source_relation_ids=(
            source_relation_ids
        ),

        relation_family=(
            relation_family
        ),

        valid_family=(
            split_families[
                "validation"
            ]
        ),

        test_family=(
            split_families[
                "test"
            ]
        ),

        num_base_relations=(
            num_base_relations
        ),

        num_model_relations=(
            num_model_relations
        ),
    )