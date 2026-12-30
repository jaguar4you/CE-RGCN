from __future__ import annotations

r"""
24_nbfnet_realistic_tie_audit_v2.py

Inference-only realistic-tie audit for the 10 final NBFNet checkpoints.

The script reuses the exact local implementation in
src/24_nbfnet_main_paired.py and changes ONLY strict_ranking() at runtime.

For every run:
  A. restore the original strict_ranking and verify that evaluate_test()
     reproduces the stored result.json MRR;
  B. replace strict_ranking by realistic / average tie ranking;
  C. re-evaluate unconstrained and type-constrained metrics;
  D. record exact-tie frequency and relation-family MRR;
  E. optionally integrate CE-RGCN / CE-RGCN-B realistic MRR from
     results/postreview_reanalysis_native/tie_run_metrics.csv.

No training, HPO, checkpoint selection, or parameter update is performed.

Legacy ranking used by the audited NBFNet main script:
    1 + #{eligible candidate score > gold score}

Realistic / average tie ranking:
    1 + #{eligible candidate score > gold score}
      + 0.5 * #{eligible non-gold candidate score == gold score}

Run from the repository root. The data directory contains the seed folders.
Use a separate input tree containing the matching training checkpoints.
For a full run, set --results-dir to that tree and --out to a separate
output directory. Run the utility check without starting an experiment:
    python src/24_nbfnet_realistic_tie_audit_v2.py --self-test
"""

import argparse
import csv
import importlib.util
import inspect
import json
import math
import random
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--repo", default="third_party/NBFNet-PyG")
    ap.add_argument("--out", default="results/nbfnet_realistic_tie_audit")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--bootstrap", type=int, default=100000)
    ap.add_argument("--bootstrap-seed", type=int, default=20261218)
    ap.add_argument("--self-test", action="store_true")
    return ap.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    return torch.device(name)


def read_json(path: Path) -> Any:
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


def graph_bootstrap_ci(
    graph_diffs: Sequence[float],
    n_boot: int,
    seed: int,
) -> Tuple[float, float]:
    vals = [float(x) for x in graph_diffs]
    if not vals:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(vals)
    boot = []
    for _ in range(n_boot):
        boot.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    boot.sort()
    return quantile_sorted(boot, 0.025), quantile_sorted(boot, 0.975)


def average_ranks(values: Sequence[float]) -> List[float]:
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


def rank_biserial(diffs: Sequence[float]) -> float:
    nz = [float(x) for x in diffs if float(x) != 0.0]
    if not nz:
        return 0.0
    ranks = average_ranks([abs(x) for x in nz])
    w_pos = sum(r for r, d in zip(ranks, nz) if d > 0)
    w_neg = sum(r for r, d in zip(ranks, nz) if d < 0)
    return (w_pos - w_neg) / (w_pos + w_neg)


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def extract_overall(metrics: Dict[str, Any]) -> Dict[str, float]:
    if "overall" in metrics and isinstance(metrics["overall"], dict):
        return {
            k: float(v)
            for k, v in metrics["overall"].items()
            if isinstance(v, (int, float))
        }
    if "MRR" in metrics:
        return {
            k: float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float))
        }
    raise KeyError(f"Cannot locate overall metrics in keys={list(metrics.keys())}")


def extract_per_family(metrics: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    obj = metrics.get("per_family", {})
    return {
        str(fam): {
            k: float(v)
            for k, v in vals.items()
            if isinstance(v, (int, float))
        }
        for fam, vals in obj.items()
    }


class TieCounter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total_queries = 0
        self.tie_queries = 0
        self.total_other_ties = 0
        self.max_other_ties = 0

    def update(self, equal_other: torch.Tensor) -> None:
        x = equal_other.detach().to("cpu", dtype=torch.int64).reshape(-1)
        self.total_queries += int(x.numel())
        self.tie_queries += int((x > 0).sum().item())
        self.total_other_ties += int(x.sum().item())
        if x.numel():
            self.max_other_ties = max(
                self.max_other_ties,
                int(x.max().item()),
            )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "total_queries": self.total_queries,
            "tie_queries": self.tie_queries,
            "tie_query_fraction": (
                self.tie_queries / self.total_queries
                if self.total_queries else 0.0
            ),
            "total_other_ties": self.total_other_ties,
            "mean_other_ties_per_query": (
                self.total_other_ties / self.total_queries
                if self.total_queries else 0.0
            ),
            "max_other_ties": self.max_other_ties,
        }


def make_realistic_ranking(counter: TieCounter):
    def realistic_ranking(
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Average rank among exact-score ties.

        This is safe for either mask convention:
          * gold excluded from mask (as in strict_negative_mask), or
          * gold included in mask.
        """
        pos = pred.gather(-1, target.unsqueeze(-1))

        if mask is None:
            eligible = torch.ones_like(pred, dtype=torch.bool)
        else:
            eligible = mask.to(dtype=torch.bool)

        greater = ((pred > pos) & eligible).sum(dim=-1).to(torch.float64)
        equal = ((pred == pos) & eligible).sum(dim=-1).to(torch.float64)

        gold_eligible = eligible.gather(
            -1, target.unsqueeze(-1)
        ).squeeze(-1)
        equal_other = equal - gold_eligible.to(torch.float64)
        equal_other = equal_other.clamp_min(0.0)

        counter.update(equal_other)
        return 1.0 + greater + 0.5 * equal_other

    return realistic_ranking


def infer_bundle_field(bundle: Any, candidates: Sequence[str]) -> Any:
    for name in candidates:
        if hasattr(bundle, name):
            return getattr(bundle, name)
    available = sorted(vars(bundle).keys()) if hasattr(bundle, "__dict__") else []
    raise AttributeError(
        f"Bundle lacks fields {list(candidates)}. Available fields: {available}"
    )


def infer_num_relation(checkpoint: Dict[str, Any], bundle: Any) -> int:
    for name in ("num_relation", "num_relations"):
        if hasattr(bundle, name):
            return int(getattr(bundle, name))

    state = checkpoint["state_dict"]
    q = state.get("query.weight")
    if torch.is_tensor(q):
        return int(q.shape[0])

    arch = checkpoint["architecture"]
    input_dim = int(arch["input_dim"])
    for key, value in state.items():
        if (
            key.endswith("relation_linear.weight")
            and torch.is_tensor(value)
            and int(value.shape[0]) % input_dim == 0
        ):
            return int(value.shape[0]) // input_dim

    raise RuntimeError("Could not infer NBFNet num_relation.")


def to_device_if_possible(obj: Any, device: torch.device) -> Any:
    if hasattr(obj, "to") and callable(obj.to):
        return obj.to(device)
    return obj


def get_eval_inputs(bundle: Any, kg: Any, device: torch.device) -> Dict[str, Any]:
    test_data = infer_bundle_field(bundle, ["test_data", "test"])

    # Adapter versions commonly expose one of these for filtered evaluation.
    filtered_data = infer_bundle_field(
        bundle,
        [
            "filtered_data",
            "full_data",
            "all_data",
            "filter_data",
            "fact_graph",
        ],
    )

    families = None
    for obj, names in [
        (bundle, ["test_family", "test_families", "families", "relation_family"]),
        (kg, ["test_family", "test_families"]),
    ]:
        for name in names:
            if hasattr(obj, name):
                candidate = getattr(obj, name)
                # Prefer a vector matching the test triple count.
                if candidate is not None:
                    families = candidate
                    break
        if families is not None:
            break
    if families is None:
        raise AttributeError("Could not locate test relation-family labels.")

    relation_names = None
    for obj, names in [
        (bundle, ["relation_names", "id_to_relation"]),
        (kg, ["id_to_relation", "relation_names"]),
    ]:
        for name in names:
            if hasattr(obj, name):
                relation_names = getattr(obj, name)
                break
        if relation_names is not None:
            break
    if relation_names is None:
        raise AttributeError("Could not locate relation names.")

    head_type_masks = getattr(kg, "head_type_masks", None)
    tail_type_masks = getattr(kg, "tail_type_masks", None)
    if head_type_masks is None or tail_type_masks is None:
        head_type_masks = infer_bundle_field(
            bundle, ["head_type_masks", "head_masks"]
        )
        tail_type_masks = infer_bundle_field(
            bundle, ["tail_type_masks", "tail_masks"]
        )

    return {
        "test_data": to_device_if_possible(test_data, device),
        "filtered_data": to_device_if_possible(filtered_data, device),
        "families": families,
        "relation_names": relation_names,
        "head_type_masks": head_type_masks,
        "tail_type_masks": tail_type_masks,
    }


def evaluate_one_protocol(
    mainmod: Any,
    model: Any,
    tasks: Any,
    inputs: Dict[str, Any],
    batch_size: int,
    type_constrained: bool,
) -> Dict[str, Any]:
    return mainmod.evaluate_test(
        model,
        tasks,
        inputs["test_data"],
        inputs["filtered_data"],
        inputs["families"],
        inputs["relation_names"],
        inputs["head_type_masks"],
        inputs["tail_type_masks"],
        int(batch_size),
        bool(type_constrained),
    )


def read_native_realistic_mrr(
    path: Path,
) -> Dict[Tuple[str, int, int], float]:
    """
    Read the output of Experiment 1 if available.
    """
    if not path.is_file():
        return {}
    out: Dict[Tuple[str, int, int], float] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("protocol") != "unconstrained":
                continue
            model = row.get("model", "")
            if model not in {"CE-RGCN", "CE-RGCN-B"}:
                continue
            key = (
                model,
                int(row["benchmark_seed"]),
                int(row["training_seed"]),
            )
            out[key] = float(row["realistic_mrr"])
    return out


def self_test() -> None:
    counter = TieCounter()
    fn = make_realistic_ranking(counter)

    pred = torch.tensor([[0.8, 0.8, 0.6, 0.9]], dtype=torch.float32)
    target = torch.tensor([0], dtype=torch.long)

    # Gold excluded from eligible mask, matching strict-negative filtering.
    mask = torch.tensor([[False, True, True, True]])
    rank = fn(pred, target, mask)
    assert abs(float(rank.item()) - 2.5) < 1e-12
    assert counter.tie_queries == 1
    assert counter.total_other_ties == 1

    assert abs(rank_biserial([1, 2, 3]) - 1.0) < 1e-12
    assert abs(rank_biserial([-1, -2, -3]) + 1.0) < 1e-12
    lo, hi = graph_bootstrap_ci([1, 1, 1, 1, 1], 1000, 7)
    assert lo == 1.0 and hi == 1.0
    print("[PASS] internal utility self-test")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return

    project = Path.cwd().resolve()
    src_dir = project / "src"
    main_path = src_dir / "24_nbfnet_main_paired.py"
    repo = (project / args.repo).resolve()
    data_root = Path(args.data_root).resolve()
    results_dir = Path(args.results_dir).resolve()
    nbf_root = results_dir / "nbfnet_main_paired"
    protocol_path = nbf_root / "protocol.json"
    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    required = [
        main_path,
        src_dir / "nbfnet_bkg_adapter.py",
        src_dir / "kgdata.py",
        repo,
        data_root,
        nbf_root,
        protocol_path,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required files/directories are missing:\n" + "\n".join(missing)
        )

    # Import the exact local NBFNet main script.
    mainmod = load_module_from_path(
        "nbfnet_main_paired_audit",
        main_path,
    )

    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    # Reproduce its compatibility setup exactly.
    mainmod.install_torch_scatter_shim(project)

    from nbfnet import layers, models, tasks
    mainmod.patch_standard_pyg_propagation(layers)
    mainmod.interface_preflight(models, tasks)

    from nbfnet_bkg_adapter import load_bkg_for_nbfnet
    from kgdata import load_kg

    original_strict_ranking = mainmod.strict_ranking
    strict_src = inspect.getsource(original_strict_ranking)
    evaluate_src = inspect.getsource(mainmod.evaluate_test)

    # Fail rather than silently auditing a different implementation.
    if "strict_ranking" not in evaluate_src:
        raise RuntimeError(
            "evaluate_test() does not call the module-level strict_ranking(). "
            "Refusing to patch an unverified evaluation path."
        )

    # Behavioral verification is more reliable than source-string matching.
    # Toy scores:
    #   candidate 0 = 0.9  (strictly greater than gold)
    #   candidate 1 = 0.8  (gold; excluded from the filter mask)
    #   candidate 2 = 0.8  (exact tie with gold)
    # Under the experiment's documented legacy rule
    #   1 + count(eligible score > gold),
    # the rank MUST be 2.0. A pessimistic >= rule would return 3.0.
    toy_pred = torch.tensor(
        [[0.9, 0.8, 0.8]],
        dtype=torch.float32,
    )
    toy_target = torch.tensor(
        [1],
        dtype=torch.long,
    )
    toy_mask = torch.tensor(
        [[True, False, True]],
        dtype=torch.bool,
    )
    toy_legacy_rank = original_strict_ranking(
        toy_pred,
        toy_target,
        toy_mask,
    )
    toy_legacy_value = float(
        toy_legacy_rank.reshape(-1)[0].item()
    )

    if abs(toy_legacy_value - 2.0) > 1e-12:
        raise RuntimeError(
            "Behavioral preflight failed for local strict_ranking(): "
            f"expected legacy strict-greater rank 2.0, got "
            f"{toy_legacy_value:.6f}. "
            "Refusing to alter tie handling until the ranking semantics "
            "are explicitly reconciled."
        )

    toy_counter = TieCounter()
    toy_realistic = make_realistic_ranking(
        toy_counter
    )(
        toy_pred,
        toy_target,
        toy_mask,
    )
    toy_realistic_value = float(
        toy_realistic.reshape(-1)[0].item()
    )
    if abs(toy_realistic_value - 2.5) > 1e-12:
        raise RuntimeError(
            "Internal realistic-ranking behavioral check failed: "
            f"expected 2.5, got {toy_realistic_value:.6f}."
        )

    print(
        "[PASS] strict_ranking behavioral preflight: "
        f"legacy={toy_legacy_value:.1f}, "
        f"realistic={toy_realistic_value:.1f}"
    )

    protocol = read_json(protocol_path)
    eval_batch_size = int(protocol.get("eval_batch_size", 8))

    print("=" * 78)
    print("NBFNET REALISTIC-TIE INFERENCE AUDIT")
    print("=" * 78)
    print("device          :", device)
    print("project         :", project)
    print("NBFNet repo     :", repo)
    print("result root     :", nbf_root)
    print("eval batch size :", eval_batch_size)
    print()
    print("[AUDITED ORIGINAL strict_ranking()]")
    print(strict_src)

    run_rows: List[Dict[str, Any]] = []
    family_rows: List[Dict[str, Any]] = []

    for bseed in BENCHMARK_SEEDS:
        data_path = data_root / f"seed_{bseed}"
        bundle = load_bkg_for_nbfnet(data_path)
        kg = load_kg(data_path)
        inputs = get_eval_inputs(bundle, kg, device)

        for tseed in TRAINING_SEEDS:
            rdir = (
                nbf_root
                / f"benchmark_{bseed}"
                / f"train_{tseed}"
            )
            checkpoint_path = rdir / "checkpoint.pt"
            result_path = rdir / "result.json"
            if not checkpoint_path.is_file() or not result_path.is_file():
                raise FileNotFoundError(
                    f"Missing run files: {checkpoint_path} / {result_path}"
                )

            checkpoint = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=False,
            )
            stored_result = read_json(result_path)

            architecture = checkpoint["architecture"]
            num_relation = infer_num_relation(checkpoint, bundle)

            model = mainmod.build_model(
                models,
                num_relation,
                architecture,
            ).to(device)
            model.load_state_dict(
                checkpoint["state_dict"],
                strict=True,
            )
            model.eval()

            print()
            print(
                f"--- benchmark={bseed} train={tseed} "
                f"num_relation={num_relation} ---"
            )

            # ------------------------------------------------------
            # A. Reproduce the original stored NBFNet evaluation.
            # ------------------------------------------------------
            mainmod.strict_ranking = original_strict_ranking

            legacy_un = evaluate_one_protocol(
                mainmod, model, tasks, inputs, eval_batch_size, False
            )
            legacy_ty = evaluate_one_protocol(
                mainmod, model, tasks, inputs, eval_batch_size, True
            )

            stored_un = stored_result["metrics"]["unconstrained"]
            stored_ty = stored_result["metrics"]["type_constrained"]

            legacy_un_o = extract_overall(legacy_un)
            legacy_ty_o = extract_overall(legacy_ty)
            stored_un_o = extract_overall(stored_un)
            stored_ty_o = extract_overall(stored_ty)

            delta_un_repro = legacy_un_o["MRR"] - stored_un_o["MRR"]
            delta_ty_repro = legacy_ty_o["MRR"] - stored_ty_o["MRR"]

            if abs(delta_un_repro) > 1e-5 or abs(delta_ty_repro) > 1e-5:
                raise RuntimeError(
                    "Stored NBFNet MRR reproduction failed: "
                    f"benchmark={bseed}, train={tseed}, "
                    f"un_delta={delta_un_repro:.3e}, "
                    f"type_delta={delta_ty_repro:.3e}"
                )

            # ------------------------------------------------------
            # B. Change ONLY tie handling.
            # ------------------------------------------------------
            counter_un = TieCounter()
            mainmod.strict_ranking = make_realistic_ranking(counter_un)
            realistic_un = evaluate_one_protocol(
                mainmod, model, tasks, inputs, eval_batch_size, False
            )

            counter_ty = TieCounter()
            mainmod.strict_ranking = make_realistic_ranking(counter_ty)
            realistic_ty = evaluate_one_protocol(
                mainmod, model, tasks, inputs, eval_batch_size, True
            )

            real_un_o = extract_overall(realistic_un)
            real_ty_o = extract_overall(realistic_ty)

            run_rows.append({
                "benchmark_seed": bseed,
                "training_seed": tseed,
                "legacy_unconstrained_mrr": legacy_un_o["MRR"],
                "realistic_unconstrained_mrr": real_un_o["MRR"],
                "unconstrained_mrr_delta": (
                    real_un_o["MRR"] - legacy_un_o["MRR"]
                ),
                "legacy_type_mrr": legacy_ty_o["MRR"],
                "realistic_type_mrr": real_ty_o["MRR"],
                "type_mrr_delta": (
                    real_ty_o["MRR"] - legacy_ty_o["MRR"]
                ),
                "legacy_h1": legacy_un_o["Hits@1"],
                "realistic_h1": real_un_o["Hits@1"],
                "legacy_h3": legacy_un_o["Hits@3"],
                "realistic_h3": real_un_o["Hits@3"],
                "legacy_h10": legacy_un_o["Hits@10"],
                "realistic_h10": real_un_o["Hits@10"],
                "unconstrained_tie_queries": counter_un.tie_queries,
                "unconstrained_total_queries": counter_un.total_queries,
                "unconstrained_tie_fraction": (
                    counter_un.tie_queries / counter_un.total_queries
                    if counter_un.total_queries else 0.0
                ),
                "unconstrained_total_other_ties": counter_un.total_other_ties,
                "unconstrained_max_other_ties": counter_un.max_other_ties,
                "type_tie_queries": counter_ty.tie_queries,
                "type_total_queries": counter_ty.total_queries,
                "type_tie_fraction": (
                    counter_ty.tie_queries / counter_ty.total_queries
                    if counter_ty.total_queries else 0.0
                ),
                "type_total_other_ties": counter_ty.total_other_ties,
                "type_max_other_ties": counter_ty.max_other_ties,
                "legacy_reproduction_delta_unconstrained": delta_un_repro,
                "legacy_reproduction_delta_type": delta_ty_repro,
            })

            legacy_fam = extract_per_family(legacy_un)
            real_fam = extract_per_family(realistic_un)
            if set(legacy_fam) != set(real_fam):
                raise RuntimeError(
                    f"Family-key mismatch for benchmark={bseed}, train={tseed}: "
                    f"legacy={sorted(legacy_fam)}, realistic={sorted(real_fam)}"
                )

            for fam in sorted(legacy_fam):
                family_rows.append({
                    "benchmark_seed": bseed,
                    "training_seed": tseed,
                    "family": fam,
                    "legacy_mrr": legacy_fam[fam]["MRR"],
                    "realistic_mrr": real_fam[fam]["MRR"],
                    "mrr_delta": (
                        real_fam[fam]["MRR"] - legacy_fam[fam]["MRR"]
                    ),
                })

            print(
                f"[PASS] legacy MRR={legacy_un_o['MRR']:.6f} "
                f"realistic={real_un_o['MRR']:.6f} "
                f"delta={real_un_o['MRR']-legacy_un_o['MRR']:+.3e} "
                f"ties={counter_un.tie_queries}/{counter_un.total_queries}"
            )

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Restore imported module state.
    mainmod.strict_ranking = original_strict_ranking

    write_csv(
        outdir / "run_level_tie_audit.csv",
        run_rows,
        [
            "benchmark_seed", "training_seed",
            "legacy_unconstrained_mrr", "realistic_unconstrained_mrr",
            "unconstrained_mrr_delta",
            "legacy_type_mrr", "realistic_type_mrr", "type_mrr_delta",
            "legacy_h1", "realistic_h1",
            "legacy_h3", "realistic_h3",
            "legacy_h10", "realistic_h10",
            "unconstrained_tie_queries", "unconstrained_total_queries",
            "unconstrained_tie_fraction",
            "unconstrained_total_other_ties",
            "unconstrained_max_other_ties",
            "type_tie_queries", "type_total_queries",
            "type_tie_fraction",
            "type_total_other_ties", "type_max_other_ties",
            "legacy_reproduction_delta_unconstrained",
            "legacy_reproduction_delta_type",
        ],
    )

    write_csv(
        outdir / "relation_family_tie_audit.csv",
        family_rows,
        [
            "benchmark_seed", "training_seed", "family",
            "legacy_mrr", "realistic_mrr", "mrr_delta",
        ],
    )

    # ------------------------------------------------------------------
    # Aggregate.
    # ------------------------------------------------------------------
    legacy_mrr = [float(r["legacy_unconstrained_mrr"]) for r in run_rows]
    realistic_mrr = [float(r["realistic_unconstrained_mrr"]) for r in run_rows]
    legacy_type = [float(r["legacy_type_mrr"]) for r in run_rows]
    realistic_type = [float(r["realistic_type_mrr"]) for r in run_rows]

    total_tie_queries = sum(int(r["unconstrained_tie_queries"]) for r in run_rows)
    total_queries = sum(int(r["unconstrained_total_queries"]) for r in run_rows)
    total_type_ties = sum(int(r["type_tie_queries"]) for r in run_rows)
    total_type_queries = sum(int(r["type_total_queries"]) for r in run_rows)

    family_summary = []
    for fam in sorted({r["family"] for r in family_rows}):
        rows = [r for r in family_rows if r["family"] == fam]
        old = [float(r["legacy_mrr"]) for r in rows]
        new = [float(r["realistic_mrr"]) for r in rows]
        family_summary.append({
            "family": fam,
            "legacy_mrr_mean": mean(old),
            "legacy_mrr_sd": sample_sd(old),
            "realistic_mrr_mean": mean(new),
            "realistic_mrr_sd": sample_sd(new),
            "realistic_minus_legacy_mean": mean(
                [b - a for a, b in zip(old, new)]
            ),
        })

    write_csv(
        outdir / "relation_family_summary.csv",
        family_summary,
        [
            "family",
            "legacy_mrr_mean", "legacy_mrr_sd",
            "realistic_mrr_mean", "realistic_mrr_sd",
            "realistic_minus_legacy_mean",
        ],
    )

    summary: Dict[str, Any] = {
        "legacy_mrr_mean": mean(legacy_mrr),
        "legacy_mrr_sd": sample_sd(legacy_mrr),
        "realistic_mrr_mean": mean(realistic_mrr),
        "realistic_mrr_sd": sample_sd(realistic_mrr),
        "realistic_minus_legacy_mrr_mean": mean(
            [b - a for a, b in zip(legacy_mrr, realistic_mrr)]
        ),
        "legacy_type_mrr_mean": mean(legacy_type),
        "realistic_type_mrr_mean": mean(realistic_type),
        "realistic_minus_legacy_type_mrr_mean": mean(
            [b - a for a, b in zip(legacy_type, realistic_type)]
        ),
        "unconstrained_tie_queries_total": total_tie_queries,
        "unconstrained_queries_total": total_queries,
        "unconstrained_tie_fraction": (
            total_tie_queries / total_queries if total_queries else 0.0
        ),
        "type_tie_queries_total": total_type_ties,
        "type_queries_total": total_type_queries,
        "type_tie_fraction": (
            total_type_ties / total_type_queries if total_type_queries else 0.0
        ),
        "max_abs_legacy_reproduction_delta_unconstrained": max(
            abs(float(r["legacy_reproduction_delta_unconstrained"]))
            for r in run_rows
        ),
        "max_abs_legacy_reproduction_delta_type": max(
            abs(float(r["legacy_reproduction_delta_type"]))
            for r in run_rows
        ),
    }

    # ------------------------------------------------------------------
    # Integrate realistic CE results from Experiment 1 if available.
    # ------------------------------------------------------------------
    native_path = (
        results_dir
        / "postreview_reanalysis_native"
        / "tie_run_metrics.csv"
    )
    native = read_native_realistic_mrr(native_path)
    pairwise_rows: List[Dict[str, Any]] = []

    nbf_map = {
        (int(r["benchmark_seed"]), int(r["training_seed"])):
            float(r["realistic_unconstrained_mrr"])
        for r in run_rows
    }

    for ce_model in ("CE-RGCN", "CE-RGCN-B"):
        if not all(
            (ce_model, b, t) in native
            for b in BENCHMARK_SEEDS
            for t in TRAINING_SEEDS
        ):
            continue

        run_diffs = [
            native[(ce_model, b, t)] - nbf_map[(b, t)]
            for b in BENCHMARK_SEEDS
            for t in TRAINING_SEEDS
        ]

        graph_diffs = []
        for b in BENCHMARK_SEEDS:
            ce_g = mean([
                native[(ce_model, b, t)]
                for t in TRAINING_SEEDS
            ])
            nb_g = mean([
                nbf_map[(b, t)]
                for t in TRAINING_SEEDS
            ])
            graph_diffs.append(ce_g - nb_g)

        lo, hi = graph_bootstrap_ci(
            graph_diffs,
            args.bootstrap,
            args.bootstrap_seed + sum(ord(c) for c in ce_model),
        )

        pairwise_rows.append({
            "comparison": f"{ce_model} vs. NBFNet",
            "run_level_mean_difference": mean(run_diffs),
            "run_wins": sum(1 for x in run_diffs if x > 0),
            "run_losses": sum(1 for x in run_diffs if x < 0),
            "run_ties": sum(1 for x in run_diffs if x == 0),
            "run_rank_biserial": rank_biserial(run_diffs),
            "graph_level_mean_difference": mean(graph_diffs),
            "graph_bootstrap_95ci_low": lo,
            "graph_bootstrap_95ci_high": hi,
            "graph_wins": sum(1 for x in graph_diffs if x > 0),
            "graph_losses": sum(1 for x in graph_diffs if x < 0),
            "graph_ties": sum(1 for x in graph_diffs if x == 0),
            "independent_graphs": len(graph_diffs),
        })

    write_csv(
        outdir / "ce_vs_nbfnet_realistic_pairwise.csv",
        pairwise_rows,
        [
            "comparison",
            "run_level_mean_difference",
            "run_wins", "run_losses", "run_ties",
            "run_rank_biserial",
            "graph_level_mean_difference",
            "graph_bootstrap_95ci_low",
            "graph_bootstrap_95ci_high",
            "graph_wins", "graph_losses", "graph_ties",
            "independent_graphs",
        ],
    )

    summary["ce_pairwise_integrated"] = bool(pairwise_rows)
    write_json(outdir / "aggregate_summary.json", summary)
    write_csv(
        outdir / "aggregate_summary.csv",
        [summary],
        list(summary.keys()),
    )

    audit_protocol = {
        "training_performed": False,
        "hpo_performed": False,
        "checkpoint_selection_changed": False,
        "checkpoints": 10,
        "benchmark_seeds": BENCHMARK_SEEDS,
        "training_seeds": TRAINING_SEEDS,
        "legacy_ranking_source": strict_src,
        "realistic_ranking": (
            "1 + count(eligible score > gold) "
            "+ 0.5 * count(eligible non-gold score == gold)"
        ),
        "changed_component": "strict_ranking only",
        "evaluate_test_reused": True,
        "filtering_reused": True,
        "type_masks_reused": True,
        "relation_family_aggregation_reused": True,
        "original_eval_batch_size": eval_batch_size,
        "native_ce_results_path": str(native_path),
        "native_ce_results_found": native_path.is_file(),
        "optimizer_or_training_state_touched": False,
    }
    write_json(outdir / "protocol.json", audit_protocol)

    print()
    print("=" * 78)
    print("[PASS] NBFNET REALISTIC-TIE AUDIT COMPLETE")
    print("=" * 78)
    print(
        "Legacy MRR    : "
        f"{summary['legacy_mrr_mean']:.6f} +/- "
        f"{summary['legacy_mrr_sd']:.6f}"
    )
    print(
        "Realistic MRR : "
        f"{summary['realistic_mrr_mean']:.6f} +/- "
        f"{summary['realistic_mrr_sd']:.6f}"
    )
    print(
        "MRR delta     : "
        f"{summary['realistic_minus_legacy_mrr_mean']:+.9f}"
    )
    print(
        "Tie queries   : "
        f"{summary['unconstrained_tie_queries_total']}/"
        f"{summary['unconstrained_queries_total']}"
    )
    print(
        "Type MRR      : "
        f"{summary['realistic_type_mrr_mean']:.6f}"
    )
    if pairwise_rows:
        print()
        print("Realistic CE-vs-NBFNet pairwise:")
        for row in pairwise_rows:
            print(
                f"  {row['comparison']}: "
                f"run diff={row['run_level_mean_difference']:+.6f}, "
                f"rb={row['run_rank_biserial']:+.4f}, "
                f"graph wins={row['graph_wins']}/"
                f"{row['independent_graphs']}"
            )
    print()
    print("Please provide:")
    print(" ", outdir / "aggregate_summary.csv")
    print(" ", outdir / "run_level_tie_audit.csv")
    print(" ", outdir / "relation_family_summary.csv")
    print(" ", outdir / "ce_vs_nbfnet_realistic_pairwise.csv")


if __name__ == "__main__":
    main()
