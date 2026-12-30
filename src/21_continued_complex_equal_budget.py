from __future__ import annotations

r"""
21_continued_complex_equal_budget.py

Equal-budget continued-ComplEx control for the CE-RGCN study.

Purpose
-------
Test whether the improvement from the shared pretrained ComplEx checkpoint can
be reproduced simply by giving ComplEx an additional optimization stage.

For each of the 10 paired runs:
  1. Load the SAME ComplEx checkpoint that is used as the CE identity start.
  2. Continue training ComplEx under the stage-2 optimization schedule stored
     in the corresponding CE-RGCN checkpoint config.
  3. Repeat using the CE-RGCN-B stage-2 optimization schedule.
  4. Select the continued-ComplEx checkpoint by validation MRR using the same
     eval_every / patience / max_epochs policy as the CE target configuration.
  5. Evaluate:
       initial ComplEx
       continued ComplEx
       final CE target
     on the test set.
  6. Report run-level and graph-level differences.

No HPO is performed and no test metric is used for model selection.

Important interpretation
------------------------
The control matches the additional optimization schedule, not architecture:
ComplEx has no residual-branch dropout, graph layers, or basis parameters.
Thus CE-specific architectural fields that do not apply to ComplEx are ignored.
The applicable stage-2 training settings are objective, learning rate, weight
decay, batch size, label smoothing, max_epochs, eval_every, patience, and
eval_batch_size.

Run from the repository root. The data directory contains the seed folders.
Use a separate input tree containing the matching training checkpoints.
For a full run, set --results-dir to that tree and --out to a separate
output directory. Run the utility check without starting an experiment:
    python src/21_continued_complex_equal_budget.py --self-test
"""

import argparse
import copy
import csv
import json
import math
import random
import re
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]
TARGETS = ["CE-RGCN", "CE-RGCN-B"]

EXPECTED_MRR = {
    "ComplEx": 0.296203,
    "CE-RGCN": 0.305862,
    "CE-RGCN-B": 0.330248,
}

TRAINING_KEYS = [
    "objective",
    "lr",
    "weight_decay",
    "batch_size",
    "label_smoothing",
    "max_epochs",
    "eval_every",
    "patience",
    "eval_batch_size",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/continued_complex_equal_budget")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--bootstrap", type=int, default=100000)
    ap.add_argument("--bootstrap-seed", type=int, default=20261218)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    return ap.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    return torch.device(name)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def sd(xs: Sequence[float]) -> float:
    return stdev(xs) if len(xs) >= 2 else 0.0


def quantile_sorted(xs: Sequence[float], q: float) -> float:
    if len(xs) == 1:
        return float(xs[0])
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    f = pos - lo
    return float(xs[lo] * (1.0 - f) + xs[hi] * f)


def graph_bootstrap_ci(xs: Sequence[float], n_boot: int, seed: int) -> Tuple[float, float]:
    vals = list(map(float, xs))
    rng = random.Random(seed)
    n = len(vals)
    boot = []
    for _ in range(n_boot):
        boot.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    boot.sort()
    return quantile_sorted(boot, 0.025), quantile_sorted(boot, 0.975)


def average_ranks(values: Sequence[float]) -> List[float]:
    idx = sorted(enumerate(values), key=lambda z: z[1])
    out = [0.0] * len(values)
    i = 0
    while i < len(idx):
        j = i + 1
        while j < len(idx) and idx[j][1] == idx[i][1]:
            j += 1
        avg = ((i + 1) + j) / 2.0
        for k in range(i, j):
            out[idx[k][0]] = avg
        i = j
    return out


def rank_biserial(diffs: Sequence[float]) -> float:
    nz = [float(x) for x in diffs if float(x) != 0.0]
    if not nz:
        return 0.0
    ranks = average_ranks([abs(x) for x in nz])
    wp = sum(r for r, d in zip(ranks, nz) if d > 0)
    wn = sum(r for r, d in zip(ranks, nz) if d < 0)
    return (wp - wn) / (wp + wn)


def metric_summary(ranks: Sequence[float]) -> Dict[str, float]:
    x = torch.tensor(list(ranks), dtype=torch.float64)
    return {
        "MRR": float((1.0 / x).mean()),
        "Hits@1": float((x <= 1.0).double().mean()),
        "Hits@3": float((x <= 3.0).double().mean()),
        "Hits@10": float((x <= 10.0).double().mean()),
        "MeanRank": float(x.mean()),
    }


def realistic_batch_ranks(
    scores: torch.Tensor,
    targets: torch.Tensor,
    filtered_sets: Sequence[Iterable[int]],
) -> List[float]:
    dev = scores.device
    rows = torch.arange(scores.shape[0], device=dev)
    target_scores = scores[rows, targets].clone()

    for i, truths in enumerate(filtered_sets):
        target_id = int(targets[i].item())
        for ent in truths:
            if int(ent) != target_id:
                scores[i, int(ent)] = float("-inf")

    greater = (scores > target_scores[:, None]).sum(dim=1).to(torch.float64)
    equal_other = (
        (scores == target_scores[:, None]).sum(dim=1).to(torch.float64) - 1.0
    ).clamp_min(0.0)
    rank = 1.0 + greater + 0.5 * equal_other
    return rank.detach().cpu().tolist()


def realistic_test_metrics(model: Any, data: Any, batch_size: int) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    triples = data.test
    tail_ranks: List[float] = []
    head_ranks: List[float] = []

    with torch.no_grad():
        cache = model.encode(data)
        dev = next(model.parameters()).device

        for start in range(0, len(triples), batch_size):
            x = triples[start:start + batch_size].to(dev)
            h, r, t = x[:, 0], x[:, 1], x[:, 2]
            scores = model.score_all_tails(h, r, cache)
            filt = [data.all_true_tails[(hh, rr)] for hh, rr, _ in x.tolist()]
            tail_ranks.extend(realistic_batch_ranks(scores, t, filt))

        hbs = max(4, batch_size // 2)
        for start in range(0, len(triples), hbs):
            x = triples[start:start + hbs].to(dev)
            h, r, t = x[:, 0], x[:, 1], x[:, 2]
            scores = model.score_all_heads(r, t, cache)
            filt = [data.all_true_heads[(rr, tt)] for _, rr, tt in x.tolist()]
            head_ranks.extend(realistic_batch_ranks(scores, h, filt))

    if was_training:
        model.train()
    return metric_summary(tail_ranks + head_ranks)


def extract_mrr(metrics_path: Path) -> float:
    obj = load_json(metrics_path)
    if isinstance(obj.get("unconstrained"), dict):
        return float(obj["unconstrained"]["MRR"])
    raise KeyError(f"Cannot extract unconstrained MRR from {metrics_path}")


def run_dir(root: Path, b: int, t: int, model: str) -> Path:
    return root / f"benchmark_{b}" / f"train_{t}" / model


def complete_root(root: Path, model: str) -> bool:
    for b in BENCHMARK_SEEDS:
        for t in TRAINING_SEEDS:
            d = run_dir(root, b, t, model)
            if not (d / "checkpoint.pt").is_file():
                return False
            if not (d / "metrics.json").is_file():
                return False
    return True


def root_mean(root: Path, model: str) -> float:
    vals = []
    for b in BENCHMARK_SEEDS:
        for t in TRAINING_SEEDS:
            vals.append(extract_mrr(run_dir(root, b, t, model) / "metrics.json"))
    return mean(vals)


def select_joint_root(results_dir: Path) -> Path:
    """
    Select one result root containing ComplEx, CE-RGCN, and CE-RGCN-B.
    Preference is given to a root matching all current manuscript means.
    """
    candidates = []
    preferred = ["final_main", "main_converged", "main"]
    for name in preferred:
        p = results_dir / name
        if p.is_dir():
            candidates.append(p)
    for p in sorted(results_dir.iterdir()) if results_dir.is_dir() else []:
        if not p.is_dir() or p in candidates:
            continue
        low = p.name.lower()
        if any(x in low for x in (
            "hpo", "random", "ablation", "capacity", "topology",
            "set_retrieval", "preflight", "statistics", "nbfnet",
        )):
            continue
        candidates.append(p)

    scored = []
    for root in candidates:
        if not all(complete_root(root, m) for m in ["ComplEx"] + TARGETS):
            continue
        means = {m: root_mean(root, m) for m in ["ComplEx"] + TARGETS}
        err = sum(abs(means[m] - EXPECTED_MRR[m]) for m in means)
        scored.append((err, root, means))

    if not scored:
        raise FileNotFoundError(
            "No single result root contains complete ComplEx/CE-RGCN/CE-RGCN-B "
            "checkpoints for all 10 runs."
        )
    scored.sort(key=lambda z: (z[0], str(z[1])))
    err, root, means = scored[0]
    print(f"[ROOT] selected {root}")
    for m, v in means.items():
        print(f"       {m:10s} mean={v:.6f} expected={EXPECTED_MRR[m]:.6f}")
    return root


def load_model_from_checkpoint(
    model_name: str,
    path: Path,
    data: Any,
    device: torch.device,
    build_model: Any,
) -> Tuple[Any, Dict[str, Any]]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck.get("config")
    if not isinstance(cfg, dict):
        raise RuntimeError(f"Missing config in checkpoint: {path}")
    model = build_model(
        model_name, data.num_entities, data.num_relations, cfg, pretrained=None
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    return model, cfg


def stage2_training_cfg(target_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Copy only training-loop settings that apply to ComplEx.
    CE-specific architecture fields (layers, bases, dropout) are not used to
    reconstruct ComplEx and therefore cannot alter its architecture.
    """
    cfg = {}
    for key in TRAINING_KEYS:
        if key in target_cfg:
            cfg[key] = copy.deepcopy(target_cfg[key])

    required = [
        "lr", "batch_size", "max_epochs", "eval_every",
        "patience", "eval_batch_size",
    ]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise KeyError(f"Target CE config is missing training fields: {missing}")

    cfg.setdefault("objective", "onevsall")
    cfg.setdefault("weight_decay", 0.0)
    cfg.setdefault("label_smoothing", 0.0)
    return cfg


def save_checkpoint(path: Path, model: Any, cfg: Dict[str, Any], extra: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "config": cfg, "extra": extra},
        path,
    )


def self_test() -> None:
    assert abs(rank_biserial([1, 2, 3]) - 1.0) < 1e-12
    assert abs(rank_biserial([-1, -2, -3]) + 1.0) < 1e-12
    lo, hi = graph_bootstrap_ci([1, 1, 1, 1, 1], 1000, 3)
    assert lo == 1.0 and hi == 1.0
    print("[PASS] utility self-test")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return

    try:
        from kgdata import load_kg
        from models import build_model
        from engine import train_model
    except Exception as exc:
        raise RuntimeError(
            "Place this script in src/ and run from the "
            "project root so kgdata/models/engine can be imported."
        ) from exc

    device = choose_device(args.device)
    data_root = Path(args.data_root).resolve()
    results_dir = Path(args.results_dir).resolve()
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("POST-REVIEW EXPERIMENT 2: CONTINUED-COMPLEX EQUAL-BUDGET CONTROL")
    print("=" * 78)
    print("device      :", device)
    print("data root   :", data_root)
    print("results dir :", results_dir)
    print("output dir  :", out_root)

    source_root = select_joint_root(results_dir)
    run_rows: List[Dict[str, Any]] = []

    for b in BENCHMARK_SEEDS:
        data = load_kg(data_root / f"seed_{b}")

        for t in TRAINING_SEEDS:
            print()
            print("-" * 78)
            print(f"benchmark={b} training_seed={t}")
            print("-" * 78)

            cx_dir = run_dir(source_root, b, t, "ComplEx")
            init_model, cx_cfg = load_model_from_checkpoint(
                "ComplEx", cx_dir / "checkpoint.pt", data, device, build_model
            )
            init_model.eval()
            initial_metrics = realistic_test_metrics(
                init_model, data, int(cx_cfg.get("eval_batch_size", 32))
            )
            initial_state = {
                k: v.detach().cpu().clone()
                for k, v in init_model.state_dict().items()
            }
            del init_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

            for target in TARGETS:
                target_dir = run_dir(source_root, b, t, target)
                target_ck = torch.load(
                    target_dir / "checkpoint.pt",
                    map_location=device,
                    weights_only=False,
                )
                target_cfg = target_ck.get("config")
                if not isinstance(target_cfg, dict):
                    raise RuntimeError(f"Missing config in {target_dir / 'checkpoint.pt'}")

                train_cfg = stage2_training_cfg(target_cfg)
                control_name = f"ComplEx-continued-for-{target}"
                out_dir = (
                    out_root / f"benchmark_{b}" / f"train_{t}" / control_name
                )
                out_dir.mkdir(parents=True, exist_ok=True)

                metrics_path = out_dir / "metrics.json"
                ckpt_path = out_dir / "checkpoint.pt"
                history_path = out_dir / "training_history.json"

                if (
                    metrics_path.is_file()
                    and ckpt_path.is_file()
                    and history_path.is_file()
                    and not args.force
                ):
                    print(f"[SKIP] {control_name}: existing completed result")
                    continued_obj = load_json(metrics_path)
                    continued_mrr = float(continued_obj["realistic"]["MRR"])
                    training = load_json(history_path)
                    best_epoch = int(continued_obj["training"]["best_epoch"])
                    best_val = float(continued_obj["training"]["best_val_mrr"])
                else:
                    control = build_model(
                        "ComplEx",
                        data.num_entities,
                        data.num_relations,
                        cx_cfg,
                        pretrained=None,
                    ).to(device)
                    control.load_state_dict(initial_state, strict=True)

                    # Verify exact starting checkpoint before continuing.
                    start_metrics = realistic_test_metrics(
                        control,
                        data,
                        int(cx_cfg.get("eval_batch_size", 32)),
                    )
                    if abs(start_metrics["MRR"] - initial_metrics["MRR"]) > 1e-10:
                        raise RuntimeError("Continued-ComplEx start state mismatch.")

                    t0 = time.perf_counter()
                    training = train_model(control, data, train_cfg, t)
                    elapsed = time.perf_counter() - t0

                    final_metrics = realistic_test_metrics(
                        control,
                        data,
                        int(train_cfg.get("eval_batch_size", 32)),
                    )
                    continued_mrr = float(final_metrics["MRR"])
                    best_epoch = int(training["best_epoch"])
                    best_val = float(training["best_val_mrr"])

                    save_checkpoint(
                        ckpt_path,
                        control,
                        cx_cfg,
                        {
                            "control": control_name,
                            "source_root": str(source_root),
                            "training_cfg": train_cfg,
                        },
                    )
                    save_json(history_path, training["history"])
                    save_json(out_dir / "training_config.json", train_cfg)
                    save_json(
                        metrics_path,
                        {
                            "realistic": final_metrics,
                            "initial_realistic": initial_metrics,
                            "training": {
                                "best_epoch": best_epoch,
                                "best_val_mrr": best_val,
                                "seconds": elapsed,
                                "epochs_completed": int(training["history"][-1]["epoch"]),
                            },
                            "source": {
                                "complEx_checkpoint": str(cx_dir / "checkpoint.pt"),
                                "target_config_checkpoint": str(target_dir / "checkpoint.pt"),
                            },
                        },
                    )
                    del control
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                # Load target CE final model for same realistic-rank evaluation.
                target_model, target_model_cfg = load_model_from_checkpoint(
                    target,
                    target_dir / "checkpoint.pt",
                    data,
                    device,
                    build_model,
                )
                target_model.eval()
                target_metrics = realistic_test_metrics(
                    target_model,
                    data,
                    int(target_model_cfg.get("eval_batch_size", 32)),
                )
                target_mrr = float(target_metrics["MRR"])
                del target_model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                row = {
                    "benchmark_seed": b,
                    "training_seed": t,
                    "target_model": target,
                    "initial_complEx_mrr": initial_metrics["MRR"],
                    "continued_complEx_mrr": continued_mrr,
                    "continued_gain_over_initial": continued_mrr - initial_metrics["MRR"],
                    "target_ce_mrr": target_mrr,
                    "target_gain_over_initial": target_mrr - initial_metrics["MRR"],
                    "target_minus_continued": target_mrr - continued_mrr,
                    "continued_best_val_mrr": best_val,
                    "continued_best_epoch": best_epoch,
                    "stage2_lr": train_cfg.get("lr"),
                    "stage2_weight_decay": train_cfg.get("weight_decay"),
                    "stage2_batch_size": train_cfg.get("batch_size"),
                    "stage2_label_smoothing": train_cfg.get("label_smoothing"),
                    "stage2_max_epochs": train_cfg.get("max_epochs"),
                    "stage2_eval_every": train_cfg.get("eval_every"),
                    "stage2_patience_evaluations": train_cfg.get("patience"),
                    "source_root": str(source_root),
                }
                run_rows.append(row)

                print(
                    f"[{target}] initialCx={initial_metrics['MRR']:.6f} "
                    f"continuedCx={continued_mrr:.6f} "
                    f"CE={target_mrr:.6f} "
                    f"CE-cont={target_mrr-continued_mrr:+.6f} "
                    f"best_epoch={best_epoch}"
                )

    write_csv(
        out_root / "run_level_results.csv",
        run_rows,
        [
            "benchmark_seed", "training_seed", "target_model",
            "initial_complEx_mrr", "continued_complEx_mrr",
            "continued_gain_over_initial", "target_ce_mrr",
            "target_gain_over_initial", "target_minus_continued",
            "continued_best_val_mrr", "continued_best_epoch",
            "stage2_lr", "stage2_weight_decay", "stage2_batch_size",
            "stage2_label_smoothing", "stage2_max_epochs",
            "stage2_eval_every", "stage2_patience_evaluations",
            "source_root",
        ],
    )

    # Run-level descriptive summaries.
    summary_rows = []
    graph_rows = []
    for target in TARGETS:
        rows = [r for r in run_rows if r["target_model"] == target]
        initial = [float(r["initial_complEx_mrr"]) for r in rows]
        cont = [float(r["continued_complEx_mrr"]) for r in rows]
        ce = [float(r["target_ce_mrr"]) for r in rows]
        diff = [float(r["target_minus_continued"]) for r in rows]
        cont_gain = [float(r["continued_gain_over_initial"]) for r in rows]
        ce_gain = [float(r["target_gain_over_initial"]) for r in rows]

        summary_rows.append({
            "target_model": target,
            "initial_complEx_mean": mean(initial),
            "initial_complEx_sd": sd(initial),
            "continued_complEx_mean": mean(cont),
            "continued_complEx_sd": sd(cont),
            "continued_gain_mean": mean(cont_gain),
            "continued_gain_sd": sd(cont_gain),
            "target_ce_mean": mean(ce),
            "target_ce_sd": sd(ce),
            "target_gain_mean": mean(ce_gain),
            "target_gain_sd": sd(ce_gain),
            "target_minus_continued_mean": mean(diff),
            "target_minus_continued_sd": sd(diff),
            "run_wins_target_over_continued": sum(1 for x in diff if x > 0),
            "run_losses_target_vs_continued": sum(1 for x in diff if x < 0),
            "run_ties": sum(1 for x in diff if x == 0),
            "run_rank_biserial": rank_biserial(diff),
        })

        graph_diffs = []
        for b in BENCHMARK_SEEDS:
            br = [r for r in rows if int(r["benchmark_seed"]) == b]
            if len(br) != 2:
                raise RuntimeError(f"Expected two training seeds for graph {b}, {target}")
            gi = mean([float(r["initial_complEx_mrr"]) for r in br])
            gc = mean([float(r["continued_complEx_mrr"]) for r in br])
            gt = mean([float(r["target_ce_mrr"]) for r in br])
            gd = gt - gc
            graph_diffs.append(gd)
            graph_rows.append({
                "target_model": target,
                "benchmark_seed": b,
                "graph_initial_complEx_mrr": gi,
                "graph_continued_complEx_mrr": gc,
                "graph_target_ce_mrr": gt,
                "graph_target_minus_continued": gd,
            })

        lo, hi = graph_bootstrap_ci(
            graph_diffs,
            args.bootstrap,
            args.bootstrap_seed + sum(ord(c) for c in target),
        )
        summary_rows[-1].update({
            "graph_mean_target_minus_continued": mean(graph_diffs),
            "graph_bootstrap_95ci_low": lo,
            "graph_bootstrap_95ci_high": hi,
            "graph_wins": sum(1 for x in graph_diffs if x > 0),
            "graph_losses": sum(1 for x in graph_diffs if x < 0),
            "graph_ties": sum(1 for x in graph_diffs if x == 0),
            "independent_graphs": len(graph_diffs),
        })

    write_csv(
        out_root / "aggregate_summary.csv",
        summary_rows,
        [
            "target_model",
            "initial_complEx_mean", "initial_complEx_sd",
            "continued_complEx_mean", "continued_complEx_sd",
            "continued_gain_mean", "continued_gain_sd",
            "target_ce_mean", "target_ce_sd",
            "target_gain_mean", "target_gain_sd",
            "target_minus_continued_mean", "target_minus_continued_sd",
            "run_wins_target_over_continued",
            "run_losses_target_vs_continued", "run_ties",
            "run_rank_biserial",
            "graph_mean_target_minus_continued",
            "graph_bootstrap_95ci_low", "graph_bootstrap_95ci_high",
            "graph_wins", "graph_losses", "graph_ties",
            "independent_graphs",
        ],
    )
    write_csv(
        out_root / "graph_level_results.csv",
        graph_rows,
        [
            "target_model", "benchmark_seed",
            "graph_initial_complEx_mrr",
            "graph_continued_complEx_mrr",
            "graph_target_ce_mrr",
            "graph_target_minus_continued",
        ],
    )

    protocol = {
        "training_performed": True,
        "control": "continued ComplEx from the exact CE warm-start checkpoint",
        "source_result_root": str(source_root),
        "independent_unit": "benchmark graph",
        "benchmark_seeds": BENCHMARK_SEEDS,
        "training_seeds": TRAINING_SEEDS,
        "targets": TARGETS,
        "training_fields_copied_from_target_config": TRAINING_KEYS,
        "ce_specific_architecture_fields_not_applied_to_complEx": [
            "layers", "bases", "dropout",
        ],
        "selection": "best validation MRR under target stage-2 eval_every/patience/max_epochs",
        "test_used_for_selection": False,
        "ranking": "realistic average rank for exact score ties",
        "bootstrap_unit": "benchmark graph",
        "bootstrap_resamples": args.bootstrap,
        "optimizer": (
            "Whatever src/engine.py train_model uses; current audited source uses "
            "torch.optim.AdamW."
        ),
    }
    save_json(out_root / "protocol.json", protocol)

    print()
    print("=" * 78)
    print("[PASS] CONTINUED-COMPLEX EQUAL-BUDGET CONTROL COMPLETE")
    print("=" * 78)
    print("Please provide:")
    print(" ", out_root / "aggregate_summary.csv")
    print(" ", out_root / "graph_level_results.csv")
    print(" ", out_root / "run_level_results.csv")


if __name__ == "__main__":
    main()
