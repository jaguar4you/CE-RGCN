from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional

import torch


@dataclass
class KGData:
    root: Path
    entity_to_id: Dict[str, int]
    id_to_entity: List[str]
    relation_to_id: Dict[str, int]
    id_to_relation: List[str]
    entity_type: List[str]
    entity_subtype: List[str]
    relation_domain: List[str]
    relation_range: List[str]
    relation_family: List[str]
    train: torch.Tensor
    valid: torch.Tensor
    test: torch.Tensor
    valid_family: List[str]
    test_family: List[str]
    all_true_tails: Dict[Tuple[int, int], Set[int]]
    all_true_heads: Dict[Tuple[int, int], Set[int]]
    tail_type_masks: torch.Tensor
    head_type_masks: torch.Tensor
    enc_edge_src: torch.Tensor
    enc_edge_rel: torch.Tensor
    enc_edge_dst: torch.Tensor

    @property
    def num_entities(self) -> int:
        return len(self.id_to_entity)

    @property
    def num_relations(self) -> int:
        return len(self.id_to_relation)


def _read_tsv(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def _matches(etype: str, subtype: str, required: str) -> bool:
    if required == 'Event':
        return etype == 'Event'
    return etype == required or subtype == required


def load_kg(seed_dir: str | Path) -> KGData:
    root = Path(seed_dir)
    entities = _read_tsv(root / 'entities.tsv')
    relations = _read_tsv(root / 'relations.tsv')

    id_to_entity = [r['entity'] for r in entities]
    entity_to_id = {e: i for i, e in enumerate(id_to_entity)}
    entity_type = [r['type'] for r in entities]
    entity_subtype = [r['subtype'] for r in entities]

    relations = sorted(relations, key=lambda r: int(r['id']))
    id_to_relation = [r['relation'] for r in relations]
    relation_to_id = {r: i for i, r in enumerate(id_to_relation)}
    relation_domain = [r['domain'] for r in relations]
    relation_range = [r['range'] for r in relations]
    relation_family = [r['family'] for r in relations]

    def load_split(name: str):
        rows = _read_tsv(root / f'{name}.tsv')
        triples = torch.tensor([
            [entity_to_id[x['head']], relation_to_id[x['relation']], entity_to_id[x['tail']]]
            for x in rows
        ], dtype=torch.long)
        families = [x['family'] for x in rows]
        return triples, families

    train, _ = load_split('train')
    valid, valid_family = load_split('validation')
    test, test_family = load_split('test')

    all_true_tails: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    all_true_heads: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for split in (train, valid, test):
        for h, r, t in split.tolist():
            all_true_tails[(h, r)].add(t)
            all_true_heads[(r, t)].add(h)

    n, m = len(id_to_entity), len(id_to_relation)
    tail_type_masks = torch.zeros((m, n), dtype=torch.bool)
    head_type_masks = torch.zeros((m, n), dtype=torch.bool)
    for r in range(m):
        dom = relation_domain[r]
        ran = relation_range[r]
        for e in range(n):
            if _matches(entity_type[e], entity_subtype[e], ran):
                tail_type_masks[r, e] = True
            if _matches(entity_type[e], entity_subtype[e], dom):
                head_type_masks[r, e] = True

    # Encoder graph: training triples plus a distinct inverse-edge type for every relation.
    src = []
    rel = []
    dst = []
    for h, r, t in train.tolist():
        src.append(h); rel.append(r); dst.append(t)
        src.append(t); rel.append(r + m); dst.append(h)

    return KGData(
        root=root,
        entity_to_id=entity_to_id,
        id_to_entity=id_to_entity,
        relation_to_id=relation_to_id,
        id_to_relation=id_to_relation,
        entity_type=entity_type,
        entity_subtype=entity_subtype,
        relation_domain=relation_domain,
        relation_range=relation_range,
        relation_family=relation_family,
        train=train,
        valid=valid,
        test=test,
        valid_family=valid_family,
        test_family=test_family,
        all_true_tails=all_true_tails,
        all_true_heads=all_true_heads,
        tail_type_masks=tail_type_masks,
        head_type_masks=head_type_masks,
        enc_edge_src=torch.tensor(src, dtype=torch.long),
        enc_edge_rel=torch.tensor(rel, dtype=torch.long),
        enc_edge_dst=torch.tensor(dst, dtype=torch.long),
    )


def build_one_vs_all_queries(triples: torch.Tensor):
    tails: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    heads: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for h, r, t in triples.tolist():
        tails[(h, r)].add(t)
        heads[(r, t)].add(h)
    tail_queries = [('tail', h, r, sorted(ts)) for (h, r), ts in tails.items()]
    head_queries = [('head', r, t, sorted(hs)) for (r, t), hs in heads.items()]
    return tail_queries + head_queries
