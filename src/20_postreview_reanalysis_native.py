from __future__ import annotations

r"""
20_postreview_reanalysis_native.py

Inference-only post-review audit for the CE-RGCN study.

This script DOES NOT train models. It reuses the final native-model checkpoints
and performs four analyses:

1) Tie-handling audit
   - reproduces the legacy optimistic filtered rank:
       1 + #{score > target}
   - computes realistic / average rank:
       1 + #{score > target} + 0.5 * #{other candidates tied with target}
   - reports exact tie frequency and metric changes.

2) Identity-start / refinement-gain audit
   - reloads the same-run ComplEx checkpoint used to initialize CE-RGCN.
   - verifies the CE identity-start score equality on a sample.
   - reports epoch-0 MRR (= warm-start ComplEx MRR by identity containment),
     final MRR, and final-minus-epoch0 refinement gain.

3) Graph-level aggregation
   - averages the two training seeds within each benchmark graph.
   - reports graph-level wins/losses and a graph-cluster bootstrap 95% CI.

4) Rank-biserial completion
   - computes matched-pairs rank-biserial effect sizes for the selected
     Table-4-style run-level comparisons.

The script is intentionally limited to the native models implemented in
src/models.py. It will additionally import original NBFNet run-level MRR values
for graph-level summaries if it can discover them in results/nbfnet_main_paired
or an integrated run_level_metrics.csv. NBFNet tie handling is audited in a
separate NBFNet-specific inference script because it uses a different adapter
and scoring interface.

Run from the repository root. The data directory contains the seed folders.
Use a separate input tree containing the matching training checkpoints.
For a full run, set --results-dir to that tree and --out to a separate
output directory. Run the utility check without starting an experiment:
    python src/20_postreview_reanalysis_native.py --self-test
"""

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]

NATIVE_MODELS = [
    "TransE", "DistMult", "ComplEx", "RotatE", "R-GCN",
    "CompGCN", "ConvE", "TuckER", "CE-RGCN", "CE-RGCN-B",
]

# Used only to choose the correct checkpoint root when more than one historical
# result tree exists. These are the manuscript's current aggregate means.
EXPECTED_MRR = {
    "TransE": 0.1920,
    "DistMult": 0.1181,
    "ComplEx": 0.2962,
    "RotatE": 0.3204,
    "R-GCN": 0.2200,
    "CompGCN": 0.1568,
    "ConvE": 0.1819,
    "TuckER": 0.2785,
    "CE-RGCN": 0.3059,
    "CE-RGCN-B": 0.3302,
    "NBFNet": 0.5907,
}

TABLE4_COMPARISONS = [
    ("CE-RGCN", "ComplEx"),
    ("CE-RGCN", "RotatE"),
    ("CE-RGCN", "TuckER"),
    ("CE-RGCN", "NBFNet"),
    ("CE-RGCN-B", "ComplEx"),
    ("CE-RGCN-B", "RotatE"),
    ("CE-RGCN-B", "TuckER"),
    ("CE-RGCN-B", "NBFNet"),
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-root",
        default="data",
        help="Directory containing seed_101, seed_211, ...",
    )
    ap.add_argument(
        "--results-dir",
        default="results",
        help="Training result directory containing main/main_converged/etc.",
    )
    ap.add_argument(
        "--out",
        default="results/postreview_reanalysis_native",
        help="Output directory.",
    )
    ap.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Evaluation device.",
    )
    ap.add_argument(
        "--bootstrap",
        type=int,
        default=100000,
        help="Number of graph-cluster bootstrap resamples.",
    )
    ap.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20261218,
        help="Deterministic bootstrap seed.",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run internal utility tests without loading the CE-RGCN project.",
    )
    return ap.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def sample_sd(xs: Sequence[float]) -> float:
    return stdev(xs) if len(xs) >= 2 else 0.0


def quantile_sorted(xs: Sequence[float], q: float) -> float:
    if not xs:
        return float("nan")
    if len(xs) == 1:
        return float(xs[0])
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    frac = pos - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


def average_ranks(values: Sequence[float]) -> List[float]:
    """Average ranks, 1-based, for ties. Smallest value receives rank 1."""
    indexed = sorted(enumerate(values), key=lambda z: z[1])
    out = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg = ((i + 1) + j) / 2.0
        for k in range(i, j):
            out[indexed[k][0]] = avg
        i = j
    return out


def rank_biserial_signed(diffs: Sequence[float]) -> float:
    """
    Matched-pairs rank-biserial effect associated with the Wilcoxon signed-rank
    statistic: (W+ - W-) / (W+ + W-). Zero differences are omitted.
    """
    nz = [float(x) for x in diffs if float(x) != 0.0]
    if not nz:
        return 0.0
    ranks = average_ranks([abs(x) for x in nz])
    w_pos = sum(r for r, d in zip(ranks, nz) if d > 0)
    w_neg = sum(r for r, d in zip(ranks, nz) if d < 0)
    den = w_pos + w_neg
    return (w_pos - w_neg) / den if den else 0.0


def cluster_bootstrap_ci(
    diffs_by_graph: Sequence[float],
    n_boot: int,
    seed: int,
) -> Tuple[float, float]:
    """
    Resample benchmark graphs (not training-seed runs) with replacement.
    The input is one paired mean difference per independent graph.
    """
    xs = [float(x) for x in diffs_by_graph]
    if not xs:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    boot = []
    n = len(xs)
    for _ in range(n_boot):
        boot.append(sum(xs[rng.randrange(n)] for _ in range(n)) / n)
    boot.sort()
    return quantile_sorted(boot, 0.025), quantile_sorted(boot, 0.975)


def metric_summary(ranks: Sequence[float]) -> Dict[str, float]:
    r = torch.tensor(list(ranks), dtype=torch.float64)
    return {
        "MRR": float((1.0 / r).mean().item()),
        "Hits@1": float((r <= 1.0).double().mean().item()),
        "Hits@3": float((r <= 3.0).double().mean().item()),
        "Hits@10": float((r <= 10.0).double().mean().item()),
        "MeanRank": float(r.mean().item()),
    }


def choose_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available.")
    return torch.device(device)


def extract_stored_mrr(metrics_path: Path) -> float:
    obj = load_json(metrics_path)
    # Native CE-RGCN result format.
    if isinstance(obj, dict) and isinstance(obj.get("unconstrained"), dict):
        if "MRR" in obj["unconstrained"]:
            return float(obj["unconstrained"]["MRR"])
    # Tolerate simple NBFNet formats.
    for key in ("MRR", "mrr", "test_mrr", "test_MRR"):
        if isinstance(obj, dict) and key in obj and isinstance(obj[key], (int, float)):
            return float(obj[key])
    for parent in ("test", "metrics", "result", "unconstrained"):
        child = obj.get(parent) if isinstance(obj, dict) else None
        if isinstance(child, dict):
            for key in ("MRR", "mrr"):
                if key in child and isinstance(child[key], (int, float)):
                    return float(child[key])
    raise KeyError(f"Cannot locate MRR in {metrics_path}")


def run_path(root: Path, bseed: int, tseed: int, model: str) -> Path:
    return root / f"benchmark_{bseed}" / f"train_{tseed}" / model


def root_complete_for_model(root: Path, model: str, require_checkpoint: bool) -> bool:
    for b in BENCHMARK_SEEDS:
        for t in TRAINING_SEEDS:
            d = run_path(root, b, t, model)
            if not (d / "metrics.json").is_file():
                return False
            if require_checkpoint and not (d / "checkpoint.pt").is_file():
                return False
    return True


def select_checkpoint_root(results_dir: Path, model: str) -> Tuple[Path, float]:
    """
    Select the historical result tree whose 10-run aggregate MRR is closest
    to the current manuscript value, requiring all checkpoints.
    """
    preferred_names = [
        "final_main",
        "main_converged",
        "main",
    ]
    candidates: List[Path] = []
    for name in preferred_names:
        p = results_dir / name
        if p.is_dir():
            candidates.append(p)

    # Also allow other direct children if they are complete, but exclude
    # obvious ablation/control trees.
    excluded_tokens = {
        "random", "ablation", "capacity", "topology", "set_retrieval",
        "hpo", "preflight", "mechanism", "statistics", "nbfnet",
    }
    for p in sorted(results_dir.iterdir()) if results_dir.is_dir() else []:
        if not p.is_dir() or p in candidates:
            continue
        low = p.name.lower()
        if any(tok in low for tok in excluded_tokens):
            continue
        candidates.append(p)

    scored = []
    for root in candidates:
        if not root_complete_for_model(root, model, require_checkpoint=True):
            continue
        vals = []
        for b in BENCHMARK_SEEDS:
            for t in TRAINING_SEEDS:
                vals.append(extract_stored_mrr(run_path(root, b, t, model) / "metrics.json"))
        agg = mean(vals)
        scored.append((abs(agg - EXPECTED_MRR[model]), root, agg))

    if not scored:
        raise FileNotFoundError(
            f"No complete 10-run checkpoint root found for {model} below {results_dir}. "
            "Expected benchmark_<seed>/train_<seed>/<model>/checkpoint.pt."
        )
    scored.sort(key=lambda x: (x[0], str(x[1])))
    _, root, agg = scored[0]
    return root, agg


def load_native_model(
    model_name: str,
    run_dir: Path,
    data: Any,
    device: torch.device,
    build_model: Any,
) -> Tuple[Any, Dict[str, Any]]:
    ck_path = run_dir / "checkpoint.pt"
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    cfg = ck.get("config")
    if not isinstance(cfg, dict):
        cfg = load_json(run_dir / "config.json")
    model = build_model(
        model_name,
        data.num_entities,
        data.num_relations,
        cfg,
        pretrained=None,
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, cfg


def _batch_ranks(
    scores: torch.Tensor,
    target_ids: torch.Tensor,
    filtered_sets: Sequence[Iterable[int]],
) -> Tuple[List[float], List[float], List[float], List[int]]:
    """
    Compute optimistic, realistic-average, and pessimistic filtered ranks.

    The target itself remains eligible. All other known true answers are
    filtered to -inf before counting greater/equal candidates.
    """
    dev = scores.device
    row = torch.arange(scores.shape[0], device=dev)
    target = scores[row, target_ids].clone()

    for i, true_entities in enumerate(filtered_sets):
        tid = int(target_ids[i].item())
        for e in true_entities:
            if int(e) != tid:
                scores[i, int(e)] = float("-inf")

    if not torch.isfinite(target).all():
        raise RuntimeError("A target score became non-finite before rank calculation.")

    greater = (scores > target[:, None]).sum(dim=1).to(torch.float64)
    equal_total = (scores == target[:, None]).sum(dim=1).to(torch.float64)
    equal_other = (equal_total - 1.0).clamp_min(0.0)

    optimistic = 1.0 + greater
    realistic = optimistic + 0.5 * equal_other
    pessimistic = optimistic + equal_other

    return (
        optimistic.detach().cpu().tolist(),
        realistic.detach().cpu().tolist(),
        pessimistic.detach().cpu().tolist(),
        equal_other.to(torch.int64).detach().cpu().tolist(),
    )


def evaluate_tie_protocol(
    model: Any,
    data: Any,
    split: str,
    type_constrained: bool,
    batch_size: int,
) -> Dict[str, Any]:
    """
    Re-evaluate a native CE-RGCN model with all three tie policies.

    Exact equality of floating-point scores defines a tie, which is the
    protocol issue discussed in KGC evaluation literature.
    """
    was_training = model.training
    model.eval()
    triples = data.valid if split in ("valid", "validation") else data.test
    families = data.valid_family if split in ("valid", "validation") else data.test_family

    opt_all: List[float] = []
    real_all: List[float] = []
    pess_all: List[float] = []
    tie_all: List[int] = []
    fam_opt: Dict[str, List[float]] = defaultdict(list)
    fam_real: Dict[str, List[float]] = defaultdict(list)
    fam_pess: Dict[str, List[float]] = defaultdict(list)
    fam_ties: Dict[str, List[int]] = defaultdict(list)

    with torch.no_grad():
        cache = model.encode(data)
        dev = next(model.parameters()).device

        # Tail queries.
        tail_records = []
        for start in range(0, len(triples), batch_size):
            x = triples[start:start + batch_size].to(dev)
            h, r, t = x[:, 0], x[:, 1], x[:, 2]
            scores = model.score_all_tails(h, r, cache)
            if type_constrained:
                mask = data.tail_type_masks[r.cpu()].to(dev)
                scores = scores.masked_fill(~mask, float("-inf"))
            filtered = [data.all_true_tails[(hh, rr)] for hh, rr, _ in x.tolist()]
            o, a, p, ties = _batch_ranks(scores, t, filtered)
            for j in range(len(x)):
                tail_records.append((start + j, o[j], a[j], p[j], ties[j]))

        # Head queries.
        head_records = []
        head_bs = max(4, batch_size // 2)
        for start in range(0, len(triples), head_bs):
            x = triples[start:start + head_bs].to(dev)
            h, r, t = x[:, 0], x[:, 1], x[:, 2]
            scores = model.score_all_heads(r, t, cache)
            if type_constrained:
                mask = data.head_type_masks[r.cpu()].to(dev)
                scores = scores.masked_fill(~mask, float("-inf"))
            filtered = [data.all_true_heads[(rr, tt)] for _, rr, tt in x.tolist()]
            o, a, p, ties = _batch_ranks(scores, h, filtered)
            for j in range(len(x)):
                head_records.append((start + j, o[j], a[j], p[j], ties[j]))

    # Preserve the same tail-then-head aggregate convention as engine.evaluate,
    # while relation-family statistics combine both directions per test triple.
    for _, o, a, p, tie in tail_records:
        opt_all.append(o)
        real_all.append(a)
        pess_all.append(p)
        tie_all.append(tie)
    for _, o, a, p, tie in head_records:
        opt_all.append(o)
        real_all.append(a)
        pess_all.append(p)
        tie_all.append(tie)

    for idx, fam in enumerate(families):
        for rec in (tail_records[idx], head_records[idx]):
            _, o, a, p, tie = rec
            fam_opt[fam].append(o)
            fam_real[fam].append(a)
            fam_pess[fam].append(p)
            fam_ties[fam].append(tie)

    if was_training:
        model.train()

    tie_queries = sum(1 for x in tie_all if x > 0)
    total_queries = len(tie_all)
    result = {
        "optimistic": metric_summary(opt_all),
        "realistic": metric_summary(real_all),
        "pessimistic": metric_summary(pess_all),
        "tie_queries": tie_queries,
        "total_queries": total_queries,
        "tie_query_fraction": tie_queries / total_queries if total_queries else 0.0,
        "mean_tied_others": mean(tie_all) if tie_all else 0.0,
        "max_tied_others": max(tie_all) if tie_all else 0,
        "per_family": {},
    }
    for fam in sorted(fam_real):
        ties = fam_ties[fam]
        result["per_family"][fam] = {
            "optimistic": metric_summary(fam_opt[fam]),
            "realistic": metric_summary(fam_real[fam]),
            "pessimistic": metric_summary(fam_pess[fam]),
            "tie_queries": sum(1 for x in ties if x > 0),
            "total_queries": len(ties),
            "tie_query_fraction": (sum(1 for x in ties if x > 0) / len(ties)) if ties else 0.0,
            "max_tied_others": max(ties) if ties else 0,
        }
    return result


def discover_nbfnet_records(results_dir: Path) -> Dict[Tuple[int, int], float]:
    """
    Best-effort discovery of the ORIGINAL NBFNet per-run MRR values.
    These values are used only for graph-level aggregation, not for the
    native tie audit.

    Priority:
      1) metrics.json below nbfnet_main_paired
      2) a run_level_metrics.csv containing NBFNet rows
    """
    out: Dict[Tuple[int, int], float] = {}

    nroot = results_dir / "nbfnet_main_paired"
    if nroot.is_dir():
        for p in nroot.rglob("*.json"):
            if p.name.lower() not in {"metrics.json", "result.json", "summary.json"}:
                continue
            text = str(p).replace("\\", "/")
            mb = re.search(r"benchmark_(\d+)", text)
            mt = re.search(r"train_(\d+)", text)
            if not (mb and mt):
                continue
            try:
                mrr = extract_stored_mrr(p)
            except Exception:
                continue
            key = (int(mb.group(1)), int(mt.group(1)))
            if key[0] in BENCHMARK_SEEDS and key[1] in TRAINING_SEEDS:
                out[key] = mrr
        if len(out) == 10:
            return out

    # CSV fallback.
    csvs = list(results_dir.rglob("run_level_metrics.csv"))
    # Prefer integrated NBFNet statistics.
    csvs.sort(key=lambda p: (0 if "nbfnet" in str(p).lower() else 1, len(str(p))))
    for p in csvs:
        try:
            with p.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            continue
        if not rows:
            continue
        cols = list(rows[0].keys())

        def find_col(cands: Sequence[str]) -> Optional[str]:
            norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in cols}
            for cand in cands:
                key = re.sub(r"[^a-z0-9]", "", cand.lower())
                if key in norm:
                    return norm[key]
            return None

        c_model = find_col(["model", "model_name"])
        c_b = find_col(["benchmark_seed", "benchmarkseed", "data_seed"])
        c_t = find_col(["training_seed", "trainingseed", "train_seed"])
        c_mrr = find_col(["MRR", "test_mrr", "unconstrained_mrr"])
        if not all([c_model, c_b, c_t, c_mrr]):
            continue
        tmp = {}
        for row in rows:
            if str(row[c_model]).strip().lower() != "nbfnet":
                continue
            try:
                key = (int(float(row[c_b])), int(float(row[c_t])))
                val = float(row[c_mrr])
            except Exception:
                continue
            if key[0] in BENCHMARK_SEEDS and key[1] in TRAINING_SEEDS:
                tmp[key] = val
        if len(tmp) == 10:
            return tmp
    return out


def run_self_test() -> None:
    assert average_ranks([1, 2, 2, 4]) == [1.0, 2.5, 2.5, 4.0]
    assert abs(rank_biserial_signed([1, 2, 3]) - 1.0) < 1e-12
    assert abs(rank_biserial_signed([-1, -2, -3]) + 1.0) < 1e-12
    assert abs(rank_biserial_signed([1, -1]) - 0.0) < 1e-12
    lo, hi = cluster_bootstrap_ci([1, 1, 1, 1, 1], 1000, 7)
    assert lo == 1.0 and hi == 1.0
    m = metric_summary([1.0, 2.0, 4.0])
    assert abs(m["MRR"] - ((1 + 0.5 + 0.25) / 3)) < 1e-12
    print("[PASS] internal utility self-test")


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    # The script is intended to live in project_root/src beside these modules.
    try:
        from kgdata import load_kg
        from models import build_model
    except Exception as exc:
        raise RuntimeError(
            "Could not import kgdata/models from the existing CE-RGCN source tree. "
            "Place this file in src/ and run it from the project root."
        ) from exc

    data_root = Path(args.data_root).resolve()
    results_dir = Path(args.results_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    print("=" * 78)
    print("POST-REVIEW REANALYSIS 1: TIES + GRAPH CLUSTERS + IDENTITY-START GAIN")
    print("=" * 78)
    print("device      :", device)
    print("data root   :", data_root)
    print("results dir :", results_dir)
    print("output dir  :", out_dir)
    print()

    # Data preflight.
    missing = []
    for b in BENCHMARK_SEEDS:
        d = data_root / f"seed_{b}"
        for fn in ("entities.tsv", "relations.tsv", "train.tsv", "validation.tsv", "test.tsv"):
            if not (d / fn).is_file():
                missing.append(str(d / fn))
    if missing:
        raise FileNotFoundError("Missing benchmark files:\n" + "\n".join(missing[:20]))

    # Select final checkpoint roots independently per model.
    root_rows = []
    selected_roots: Dict[str, Path] = {}
    for model_name in NATIVE_MODELS:
        root, stored_mean = select_checkpoint_root(results_dir, model_name)
        selected_roots[model_name] = root
        root_rows.append({
            "model": model_name,
            "checkpoint_root": str(root),
            "stored_10run_mrr_mean": stored_mean,
            "manuscript_expected_mrr": EXPECTED_MRR[model_name],
            "abs_difference": abs(stored_mean - EXPECTED_MRR[model_name]),
        })
        print(
            f"[ROOT] {model_name:10s} -> {root.name:20s} "
            f"mean={stored_mean:.6f} expected={EXPECTED_MRR[model_name]:.4f}"
        )
    write_csv(
        out_dir / "root_selection.csv",
        root_rows,
        ["model", "checkpoint_root", "stored_10run_mrr_mean",
         "manuscript_expected_mrr", "abs_difference"],
    )

    tie_rows: List[Dict[str, Any]] = []
    family_rows: List[Dict[str, Any]] = []
    realistic_run_mrr: Dict[Tuple[str, int, int], float] = {}
    epoch0_rows: List[Dict[str, Any]] = []

    data_cache: Dict[int, Any] = {}

    for b in BENCHMARK_SEEDS:
        data = load_kg(data_root / f"seed_{b}")
        data_cache[b] = data

        for t in TRAINING_SEEDS:
            print()
            print("-" * 78)
            print(f"benchmark={b} training_seed={t}")
            print("-" * 78)

            for model_name in NATIVE_MODELS:
                root = selected_roots[model_name]
                rdir = run_path(root, b, t, model_name)
                model, cfg = load_native_model(model_name, rdir, data, device, build_model)

                for protocol, typed in [("unconstrained", False), ("type_constrained", True)]:
                    audit = evaluate_tie_protocol(
                        model,
                        data,
                        split="test",
                        type_constrained=typed,
                        batch_size=int(cfg.get("eval_batch_size", 32)),
                    )
                    stored = load_json(rdir / "metrics.json")
                    stored_mrr = float(stored[protocol]["MRR"])
                    reproduced_opt = float(audit["optimistic"]["MRR"])
                    delta_stored = reproduced_opt - stored_mrr

                    # Tiny differences can arise from CUDA / batched matrix
                    # multiplication order even when the checkpoint and ranking
                    # protocol are identical. Treat <=1e-5 absolute MRR as a
                    # numerically equivalent reproduction; warn above 2e-6.
                    abs_delta_stored = abs(delta_stored)
                    if abs_delta_stored > 1e-5:
                        raise RuntimeError(
                            f"Optimistic-rank reproduction failed: "
                            f"{model_name} benchmark={b} train={t} protocol={protocol} "
                            f"stored={stored_mrr:.9f} recomputed={reproduced_opt:.9f} "
                            f"delta={delta_stored:.3e}. "
                            "The discrepancy is too large for ordinary floating-point "
                            "variation; verify the selected checkpoint/result root."
                        )
                    if abs_delta_stored > 2e-6:
                        print(
                            f"[WARN] small optimistic-rank reproduction delta: "
                            f"{model_name} benchmark={b} train={t} protocol={protocol} "
                            f"delta={delta_stored:.3e}",
                            flush=True,
                        )

                    row = {
                        "benchmark_seed": b,
                        "training_seed": t,
                        "model": model_name,
                        "protocol": protocol,
                        "stored_optimistic_mrr": stored_mrr,
                        "recomputed_optimistic_mrr": reproduced_opt,
                        "reproduction_delta_mrr": delta_stored,
                        "realistic_mrr": audit["realistic"]["MRR"],
                        "pessimistic_mrr": audit["pessimistic"]["MRR"],
                        "realistic_minus_optimistic_mrr": (
                            audit["realistic"]["MRR"] - reproduced_opt
                        ),
                        "optimistic_hits1": audit["optimistic"]["Hits@1"],
                        "realistic_hits1": audit["realistic"]["Hits@1"],
                        "optimistic_hits3": audit["optimistic"]["Hits@3"],
                        "realistic_hits3": audit["realistic"]["Hits@3"],
                        "optimistic_hits10": audit["optimistic"]["Hits@10"],
                        "realistic_hits10": audit["realistic"]["Hits@10"],
                        "tie_queries": audit["tie_queries"],
                        "total_queries": audit["total_queries"],
                        "tie_query_fraction": audit["tie_query_fraction"],
                        "mean_tied_others": audit["mean_tied_others"],
                        "max_tied_others": audit["max_tied_others"],
                        "checkpoint_root": str(root),
                    }
                    tie_rows.append(row)

                    if protocol == "unconstrained":
                        realistic_run_mrr[(model_name, b, t)] = audit["realistic"]["MRR"]

                    for fam, fobj in audit["per_family"].items():
                        family_rows.append({
                            "benchmark_seed": b,
                            "training_seed": t,
                            "model": model_name,
                            "protocol": protocol,
                            "family": fam,
                            "optimistic_mrr": fobj["optimistic"]["MRR"],
                            "realistic_mrr": fobj["realistic"]["MRR"],
                            "pessimistic_mrr": fobj["pessimistic"]["MRR"],
                            "realistic_minus_optimistic_mrr": (
                                fobj["realistic"]["MRR"] - fobj["optimistic"]["MRR"]
                            ),
                            "tie_queries": fobj["tie_queries"],
                            "total_queries": fobj["total_queries"],
                            "tie_query_fraction": fobj["tie_query_fraction"],
                            "max_tied_others": fobj["max_tied_others"],
                        })

                    print(
                        f"[TIE] {model_name:10s} {protocol:16s} "
                        f"MRR opt={reproduced_opt:.6f} real={audit['realistic']['MRR']:.6f} "
                        f"tie_q={audit['tie_queries']}/{audit['total_queries']}"
                    )

                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Identity-start refinement audit.
            #
            # IMPORTANT: the warm-start checkpoint must be the ComplEx checkpoint
            # stored beside the CE run whenever that checkpoint exists. This lets
            # us empirically determine whether the Table-2 ComplEx baseline and the
            # actual warm-start source are identical or are separate checkpoints.
            main_complex_root = selected_roots["ComplEx"]
            main_complex_real = realistic_run_mrr[("ComplEx", b, t)]

            for ce_name in ("CE-RGCN", "CE-RGCN-B"):
                ceroot = selected_roots[ce_name]
                cedir = run_path(ceroot, b, t, ce_name)

                same_tree_complex_dir = run_path(ceroot, b, t, "ComplEx")
                if (same_tree_complex_dir / "checkpoint.pt").is_file():
                    warm_complex_root = ceroot
                    warm_complex_dir = same_tree_complex_dir
                else:
                    warm_complex_root = main_complex_root
                    warm_complex_dir = run_path(
                        main_complex_root, b, t, "ComplEx"
                    )

                complex_model, complex_cfg = load_native_model(
                    "ComplEx",
                    warm_complex_dir,
                    data,
                    device,
                    build_model,
                )
                complex_model.eval()
                complex_export = {
                    k: v.detach().cpu()
                    for k, v in complex_model.export_complex().items()
                }

                warm_complex_audit = evaluate_tie_protocol(
                    complex_model,
                    data,
                    split="test",
                    type_constrained=False,
                    batch_size=int(complex_cfg.get("eval_batch_size", 32)),
                )
                warm_complex_real = warm_complex_audit["realistic"]["MRR"]

                ce_ck = torch.load(
                    cedir / "checkpoint.pt",
                    map_location=device,
                    weights_only=False,
                )
                ce_cfg = ce_ck.get("config")
                if not isinstance(ce_cfg, dict):
                    ce_cfg = load_json(cedir / "config.json")

                init_model = build_model(
                    ce_name,
                    data.num_entities,
                    data.num_relations,
                    ce_cfg,
                    pretrained=complex_export,
                ).to(device)
                init_model.eval()
                identity_error = init_model.identity_error(
                    data, complex_model, 1024
                )

                init_audit = evaluate_tie_protocol(
                    init_model,
                    data,
                    split="test",
                    type_constrained=False,
                    batch_size=int(ce_cfg.get("eval_batch_size", 32)),
                )
                epoch0_mrr = init_audit["realistic"]["MRR"]
                final_mrr = realistic_run_mrr[(ce_name, b, t)]

                epoch0_rows.append({
                    "benchmark_seed": b,
                    "training_seed": t,
                    "model": ce_name,
                    "identity_start_max_abs_error": identity_error,
                    "main_table_complEx_realistic_mrr": main_complex_real,
                    "warmstart_complEx_realistic_mrr": warm_complex_real,
                    "warmstart_minus_main_table_complEx_mrr": (
                        warm_complex_real - main_complex_real
                    ),
                    "epoch0_ce_realistic_mrr": epoch0_mrr,
                    "epoch0_minus_warmstart_complEx_mrr": (
                        epoch0_mrr - warm_complex_real
                    ),
                    "final_realistic_mrr": final_mrr,
                    "refinement_gain_final_minus_epoch0": (
                        final_mrr - epoch0_mrr
                    ),
                    "main_complEx_checkpoint_root": str(main_complex_root),
                    "warmstart_complEx_checkpoint_root": str(warm_complex_root),
                    "ce_checkpoint_root": str(ceroot),
                })
                print(
                    f"[E0 ] {ce_name:10s} "
                    f"mainCx={main_complex_real:.6f} "
                    f"warmCx={warm_complex_real:.6f} "
                    f"epoch0={epoch0_mrr:.6f} final={final_mrr:.6f} "
                    f"gain={final_mrr-epoch0_mrr:+.6f} "
                    f"id_err={identity_error:.3e}"
                )

                del init_model
                del complex_model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # Save tie-level results.
    tie_fields = [
        "benchmark_seed", "training_seed", "model", "protocol",
        "stored_optimistic_mrr", "recomputed_optimistic_mrr",
        "reproduction_delta_mrr",
        "realistic_mrr", "pessimistic_mrr",
        "realistic_minus_optimistic_mrr",
        "optimistic_hits1", "realistic_hits1",
        "optimistic_hits3", "realistic_hits3",
        "optimistic_hits10", "realistic_hits10",
        "tie_queries", "total_queries", "tie_query_fraction",
        "mean_tied_others", "max_tied_others", "checkpoint_root",
    ]
    write_csv(out_dir / "tie_run_metrics.csv", tie_rows, tie_fields)
    write_csv(
        out_dir / "tie_family_metrics.csv",
        family_rows,
        [
            "benchmark_seed", "training_seed", "model", "protocol", "family",
            "optimistic_mrr", "realistic_mrr", "pessimistic_mrr",
            "realistic_minus_optimistic_mrr",
            "tie_queries", "total_queries", "tie_query_fraction", "max_tied_others",
        ],
    )
    write_csv(
        out_dir / "epoch0_refinement.csv",
        epoch0_rows,
        [
            "benchmark_seed", "training_seed", "model",
            "identity_start_max_abs_error",
            "main_table_complEx_realistic_mrr",
            "warmstart_complEx_realistic_mrr",
            "warmstart_minus_main_table_complEx_mrr",
            "epoch0_ce_realistic_mrr",
            "epoch0_minus_warmstart_complEx_mrr",
            "final_realistic_mrr",
            "refinement_gain_final_minus_epoch0",
            "main_complEx_checkpoint_root",
            "warmstart_complEx_checkpoint_root",
            "ce_checkpoint_root",
        ],
    )

    # Aggregate tie audit.
    tie_summary_rows = []
    for model_name in NATIVE_MODELS:
        for protocol in ("unconstrained", "type_constrained"):
            rows = [
                r for r in tie_rows
                if r["model"] == model_name and r["protocol"] == protocol
            ]
            opt = [float(r["recomputed_optimistic_mrr"]) for r in rows]
            real = [float(r["realistic_mrr"]) for r in rows]
            tq = sum(int(r["tie_queries"]) for r in rows)
            totalq = sum(int(r["total_queries"]) for r in rows)
            tie_summary_rows.append({
                "model": model_name,
                "protocol": protocol,
                "optimistic_mrr_mean": mean(opt),
                "optimistic_mrr_sd": sample_sd(opt),
                "realistic_mrr_mean": mean(real),
                "realistic_mrr_sd": sample_sd(real),
                "realistic_minus_optimistic_mean": mean(
                    [b - a for a, b in zip(opt, real)]
                ),
                "tie_queries_total": tq,
                "queries_total": totalq,
                "tie_query_fraction": tq / totalq if totalq else 0.0,
                "max_tied_others": max(int(r["max_tied_others"]) for r in rows),
            })
    write_csv(
        out_dir / "tie_aggregate_summary.csv",
        tie_summary_rows,
        [
            "model", "protocol",
            "optimistic_mrr_mean", "optimistic_mrr_sd",
            "realistic_mrr_mean", "realistic_mrr_sd",
            "realistic_minus_optimistic_mean",
            "tie_queries_total", "queries_total",
            "tie_query_fraction", "max_tied_others",
        ],
    )

    # Refinement aggregate.
    refine_summary_rows = []
    for ce_name in ("CE-RGCN", "CE-RGCN-B"):
        rows = [r for r in epoch0_rows if r["model"] == ce_name]
        e0 = [float(r["epoch0_ce_realistic_mrr"]) for r in rows]
        fin = [float(r["final_realistic_mrr"]) for r in rows]
        gain = [float(r["refinement_gain_final_minus_epoch0"]) for r in rows]
        refine_summary_rows.append({
            "model": ce_name,
            "epoch0_mrr_mean": mean(e0),
            "epoch0_mrr_sd": sample_sd(e0),
            "final_mrr_mean": mean(fin),
            "final_mrr_sd": sample_sd(fin),
            "refinement_gain_mean": mean(gain),
            "refinement_gain_sd": sample_sd(gain),
            "positive_gain_runs": sum(1 for x in gain if x > 0),
            "negative_gain_runs": sum(1 for x in gain if x < 0),
            "zero_gain_runs": sum(1 for x in gain if x == 0),
            "max_identity_error": max(float(r["identity_start_max_abs_error"]) for r in rows),
            "max_abs_epoch0_minus_warmstart_complEx": max(
                abs(float(r["epoch0_minus_warmstart_complEx_mrr"]))
                for r in rows
            ),
            "warmstart_equals_main_table_complEx_all_runs": all(
                abs(float(r["warmstart_minus_main_table_complEx_mrr"])) < 5e-7
                for r in rows
            ),
        })
    write_csv(
        out_dir / "epoch0_refinement_summary.csv",
        refine_summary_rows,
        [
            "model", "epoch0_mrr_mean", "epoch0_mrr_sd",
            "final_mrr_mean", "final_mrr_sd",
            "refinement_gain_mean", "refinement_gain_sd",
            "positive_gain_runs", "negative_gain_runs", "zero_gain_runs",
            "max_identity_error",
            "max_abs_epoch0_minus_warmstart_complEx",
            "warmstart_equals_main_table_complEx_all_runs",
        ],
    )

    # Add NBFNet original run MRR for graph-level aggregation if discoverable.
    nbf_records = discover_nbfnet_records(results_dir)
    if len(nbf_records) == 10:
        for (b, t), v in nbf_records.items():
            realistic_run_mrr[("NBFNet", b, t)] = float(v)
        print("\n[NBFNet] Imported 10 original per-run MRR values for graph-level summaries.")
        print("         NBFNet tie handling is NOT audited by this native-model script.")
    else:
        print(
            f"\n[WARN] NBFNet per-run discovery found {len(nbf_records)}/10 runs. "
            "Graph-level NBFNet comparisons will be omitted in this step."
        )

    # Graph-level model means (two training seeds averaged within each graph).
    graph_rows = []
    models_for_graph = sorted({k[0] for k in realistic_run_mrr})
    graph_mean_map: Dict[Tuple[str, int], float] = {}
    for model_name in models_for_graph:
        for b in BENCHMARK_SEEDS:
            vals = [
                realistic_run_mrr[(model_name, b, t)]
                for t in TRAINING_SEEDS
                if (model_name, b, t) in realistic_run_mrr
            ]
            if len(vals) != 2:
                continue
            gmean = mean(vals)
            graph_mean_map[(model_name, b)] = gmean
            graph_rows.append({
                "model": model_name,
                "benchmark_seed": b,
                "training_seed_17_mrr": realistic_run_mrr[(model_name, b, 17)],
                "training_seed_43_mrr": realistic_run_mrr[(model_name, b, 43)],
                "graph_mean_mrr": gmean,
                "metric_source": (
                    "original_NBFNet_MRR"
                    if model_name == "NBFNet"
                    else "realistic_native_MRR"
                ),
            })
    write_csv(
        out_dir / "graph_level_model_mrr.csv",
        graph_rows,
        [
            "model", "benchmark_seed",
            "training_seed_17_mrr", "training_seed_43_mrr",
            "graph_mean_mrr", "metric_source",
        ],
    )

    # Table-4-style pairwise summaries: cluster bootstrap over five graph means.
    graph_pair_rows = []
    run_effect_rows = []
    for a, bmodel in TABLE4_COMPARISONS:
        run_diffs = []
        complete_run = True
        for bs in BENCHMARK_SEEDS:
            for ts in TRAINING_SEEDS:
                ka = (a, bs, ts)
                kb = (bmodel, bs, ts)
                if ka not in realistic_run_mrr or kb not in realistic_run_mrr:
                    complete_run = False
                    break
                run_diffs.append(realistic_run_mrr[ka] - realistic_run_mrr[kb])
            if not complete_run:
                break

        if complete_run:
            run_effect_rows.append({
                "comparison": f"{a} vs. {bmodel}",
                "run_level_mean_difference": mean(run_diffs),
                "run_level_wins": sum(1 for x in run_diffs if x > 0),
                "run_level_losses": sum(1 for x in run_diffs if x < 0),
                "run_level_ties": sum(1 for x in run_diffs if x == 0),
                "run_level_rank_biserial": rank_biserial_signed(run_diffs),
                "note": (
                    "NBFNet MRR is original protocol; native-model MRR is realistic-tie protocol."
                    if bmodel == "NBFNet"
                    else "Both models use realistic-tie protocol."
                ),
            })

        graph_diffs = []
        complete_graph = True
        for bs in BENCHMARK_SEEDS:
            ka = (a, bs)
            kb = (bmodel, bs)
            if ka not in graph_mean_map or kb not in graph_mean_map:
                complete_graph = False
                break
            graph_diffs.append(graph_mean_map[ka] - graph_mean_map[kb])

        if not complete_graph:
            continue
        lo, hi = cluster_bootstrap_ci(
            graph_diffs,
            n_boot=args.bootstrap,
            seed=args.bootstrap_seed + sum(ord(c) for c in f"{a}|{bmodel}"),
        )
        graph_pair_rows.append({
            "comparison": f"{a} vs. {bmodel}",
            "graph_level_mean_difference": mean(graph_diffs),
            "cluster_bootstrap_95ci_low": lo,
            "cluster_bootstrap_95ci_high": hi,
            "graph_wins": sum(1 for x in graph_diffs if x > 0),
            "graph_losses": sum(1 for x in graph_diffs if x < 0),
            "graph_ties": sum(1 for x in graph_diffs if x == 0),
            "independent_graphs": len(graph_diffs),
            "note": (
                "NBFNet MRR is original protocol pending NBFNet-specific tie audit."
                if bmodel == "NBFNet"
                else "Both models use realistic-tie protocol."
            ),
        })

    write_csv(
        out_dir / "run_level_rank_biserial.csv",
        run_effect_rows,
        [
            "comparison", "run_level_mean_difference",
            "run_level_wins", "run_level_losses", "run_level_ties",
            "run_level_rank_biserial", "note",
        ],
    )
    write_csv(
        out_dir / "graph_level_pairwise.csv",
        graph_pair_rows,
        [
            "comparison", "graph_level_mean_difference",
            "cluster_bootstrap_95ci_low", "cluster_bootstrap_95ci_high",
            "graph_wins", "graph_losses", "graph_ties",
            "independent_graphs", "note",
        ],
    )

    protocol = {
        "script": "20_postreview_reanalysis_native.py",
        "training_performed": False,
        "benchmark_seeds": BENCHMARK_SEEDS,
        "training_seeds": TRAINING_SEEDS,
        "independent_unit": "benchmark graph",
        "repeated_measurement_within_graph": "two training seeds",
        "tie_policy_legacy": "optimistic: 1 + count(score > target)",
        "tie_policy_reanalysis": (
            "realistic/average: 1 + count(score > target) "
            "+ 0.5*count(other eligible scores == target)"
        ),
        "bootstrap_unit": "benchmark graph",
        "bootstrap_resamples": args.bootstrap,
        "bootstrap_seed": args.bootstrap_seed,
        "native_models": NATIVE_MODELS,
        "selected_checkpoint_roots": {
            k: str(v) for k, v in selected_roots.items()
        },
        "nbfnet_run_records_imported": len(nbf_records),
        "nbfnet_tie_audited_here": False,
        "optimizer_code_audit": (
            "Existing src/engine.py imports torch.optim.AdamW and both "
            "train_negative/train_onevsall instantiate AdamW."
        ),
    }
    write_json(out_dir / "protocol.json", protocol)

    print()
    print("=" * 78)
    print("[PASS] POST-REVIEW REANALYSIS 1 COMPLETED")
    print("=" * 78)
    print("Outputs:")
    for fn in [
        "root_selection.csv",
        "tie_run_metrics.csv",
        "tie_aggregate_summary.csv",
        "tie_family_metrics.csv",
        "epoch0_refinement.csv",
        "epoch0_refinement_summary.csv",
        "graph_level_model_mrr.csv",
        "graph_level_pairwise.csv",
        "run_level_rank_biserial.csv",
        "protocol.json",
    ]:
        print(" ", out_dir / fn)
    print()
    print("Please return the console output plus:")
    print("  tie_aggregate_summary.csv")
    print("  epoch0_refinement_summary.csv")
    print("  graph_level_pairwise.csv")
    print("  run_level_rank_biserial.csv")


if __name__ == "__main__":
    main()
