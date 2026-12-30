from __future__ import annotations

r"""
22_random_init_cergcnb_tuning.py

Random-initialized CE-RGCN-B control with validation-only tuning.

Purpose
-------
Address the concern that the previously reported random-init CE-RGCN-B result
(about 0.0678 MRR) reused a warm-start-tuned learning rate (1e-4), which may be
too small for training from scratch.

Design
------
Phase A: development-only tuning
  - benchmark seed: 701
  - training seed : 31027
  - architecture fixed to the final CE-RGCN-B architecture/configuration
  - tune ONLY learning rate and dropout:
        lr      in {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}
        dropout in {0.0, 0.2}
  - select by best validation MRR only
  - no test metric is used for selection

Phase B: final paired evaluation
  - freeze the selected random-init config
  - evaluate benchmark seeds {101,211,307,401,503}
  - training seeds {17,43}
  - compare against the existing warm-start CE-RGCN-B checkpoints
  - report run-level and graph-level summaries

Important
---------
The model is explicitly seeded BEFORE construction, because src/engine.py
sets the seed inside train_model(), which is too late to control random
parameter initialization if the model has already been created.

Run from the repository root. The data directory contains the seed folders.
Use a separate input tree containing the matching training checkpoints.
For a full run, set --results-dir to that tree and --out to a separate
output directory. Run the utility check without starting an experiment:
    python src/22_random_init_cergcnb_tuning.py --self-test
"""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Sequence, Tuple

import torch


DEV_BENCHMARK_SEED = 701
DEV_TRAINING_SEED = 31027
BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]

LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
DROPOUT_GRID = [0.0, 0.2]

EXPECTED_WARM_MRR = 0.330248


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/random_init_cergcnb_tuned")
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
        raise RuntimeError("CUDA requested but unavailable.")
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
    frac = pos - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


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


def realistic_batch_ranks(
    scores: torch.Tensor,
    targets: torch.Tensor,
    filtered_sets,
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
    ranks = 1.0 + greater + 0.5 * equal_other
    return ranks.detach().cpu().tolist()


def metric_summary(ranks: Sequence[float]) -> Dict[str, float]:
    x = torch.tensor(list(ranks), dtype=torch.float64)
    return {
        "MRR": float((1.0 / x).mean()),
        "Hits@1": float((x <= 1.0).double().mean()),
        "Hits@3": float((x <= 3.0).double().mean()),
        "Hits@10": float((x <= 10.0).double().mean()),
        "MeanRank": float(x.mean()),
    }


def realistic_test_metrics(model: Any, data: Any, batch_size: int) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    triples = data.test
    tail_ranks = []
    head_ranks = []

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
    return float(obj["unconstrained"]["MRR"])


def run_dir(root: Path, b: int, t: int, model: str) -> Path:
    return root / f"benchmark_{b}" / f"train_{t}" / model


def complete_warm_root(root: Path) -> bool:
    for b in BENCHMARK_SEEDS:
        for t in TRAINING_SEEDS:
            d = run_dir(root, b, t, "CE-RGCN-B")
            if not (d / "checkpoint.pt").is_file():
                return False
            if not (d / "metrics.json").is_file():
                return False
    return True


def select_warm_root(results_dir: Path) -> Path:
    candidates = []
    for name in ["final_main", "main_converged", "main"]:
        p = results_dir / name
        if p.is_dir():
            candidates.append(p)

    scored = []
    for root in candidates:
        if not complete_warm_root(root):
            continue
        vals = []
        for b in BENCHMARK_SEEDS:
            for t in TRAINING_SEEDS:
                vals.append(extract_mrr(run_dir(root, b, t, "CE-RGCN-B") / "metrics.json"))
        agg = mean(vals)
        scored.append((abs(agg - EXPECTED_WARM_MRR), root, agg))

    if not scored:
        raise FileNotFoundError("No complete warm CE-RGCN-B result root found.")
    scored.sort(key=lambda z: z[0])
    _, root, agg = scored[0]
    print(f"[ROOT] warm CE-RGCN-B: {root} mean={agg:.6f}")
    return root


def load_warm_cfg(root: Path) -> Dict[str, Any]:
    # Use a final paired-run checkpoint config as the architecture/base config.
    p = run_dir(root, 101, 17, "CE-RGCN-B") / "checkpoint.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    cfg = ck.get("config")
    if not isinstance(cfg, dict):
        raise RuntimeError(f"Missing config in {p}")
    return dict(cfg)


def build_random_model(
    data: Any,
    cfg: Dict[str, Any],
    seed: int,
    device: torch.device,
    build_model: Any,
    set_seed: Any,
):
    # Critical: seed BEFORE parameter initialization.
    set_seed(seed)
    model = build_model(
        "CE-RGCN-B",
        data.num_entities,
        data.num_relations,
        cfg,
        pretrained=None,
    ).to(device)
    return model


def load_warm_model(
    root: Path,
    b: int,
    t: int,
    data: Any,
    device: torch.device,
    build_model: Any,
):
    p = run_dir(root, b, t, "CE-RGCN-B") / "checkpoint.pt"
    ck = torch.load(p, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_model(
        "CE-RGCN-B",
        data.num_entities,
        data.num_relations,
        cfg,
        pretrained=None,
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, cfg


def self_test() -> None:
    assert abs(rank_biserial([1, 2, 3]) - 1.0) < 1e-12
    assert abs(rank_biserial([-1, -2, -3]) + 1.0) < 1e-12
    lo, hi = graph_bootstrap_ci([1, 1, 1, 1, 1], 1000, 9)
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
        from engine import train_model, set_seed
    except Exception as exc:
        raise RuntimeError(
            "Place this file in src/ and run from the project root."
        ) from exc

    device = choose_device(args.device)
    data_root = Path(args.data_root).resolve()
    results_dir = Path(args.results_dir).resolve()
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("POST-REVIEW EXPERIMENT 3: RANDOM-INIT CE-RGCN-B TUNING")
    print("=" * 78)
    print("device      :", device)
    print("data root   :", data_root)
    print("results dir :", results_dir)
    print("output dir  :", out_root)

    dev_dir = data_root / f"seed_{DEV_BENCHMARK_SEED}"
    if not dev_dir.is_dir():
        raise FileNotFoundError(
            f"Development benchmark {dev_dir} is missing. "
            "The original HPO protocol used benchmark seed 701."
        )

    warm_root = select_warm_root(results_dir)
    base_cfg = load_warm_cfg(warm_root)

    print("\nBase CE-RGCN-B config:")
    print(json.dumps(base_cfg, indent=2))

    # ------------------------------------------------------------------
    # Phase A: validation-only mini-HPO for RANDOM initialization.
    # ------------------------------------------------------------------
    print()
    print("=" * 78)
    print("PHASE A: DEVELOPMENT-ONLY RANDOM-INIT TUNING")
    print("=" * 78)
    dev_data = load_kg(dev_dir)
    trial_rows = []

    trial_id = 0
    for lr in LR_GRID:
        for dropout in DROPOUT_GRID:
            trial_id += 1
            cfg = dict(base_cfg)
            cfg["lr"] = float(lr)
            cfg["dropout"] = float(dropout)

            trial_dir = out_root / "dev_hpo" / f"trial_{trial_id:02d}"
            summary_path = trial_dir / "summary.json"

            if summary_path.is_file() and not args.force:
                summary = load_json(summary_path)
                print(
                    f"[SKIP] trial={trial_id:02d} lr={lr:g} dropout={dropout:.1f} "
                    f"val={summary['best_val_mrr']:.6f}"
                )
            else:
                trial_dir.mkdir(parents=True, exist_ok=True)
                model = build_random_model(
                    dev_data, cfg, DEV_TRAINING_SEED, device, build_model, set_seed
                )
                t0 = time.perf_counter()
                training = train_model(
                    model,
                    dev_data,
                    cfg,
                    DEV_TRAINING_SEED,
                )
                elapsed = time.perf_counter() - t0

                summary = {
                    "trial_id": trial_id,
                    "lr": float(lr),
                    "dropout": float(dropout),
                    "best_val_mrr": float(training["best_val_mrr"]),
                    "best_epoch": int(training["best_epoch"]),
                    "seconds": elapsed,
                    "config": cfg,
                    "test_scored": False,
                }
                save_json(summary_path, summary)
                save_json(trial_dir / "training_history.json", training["history"])
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                print(
                    f"[DEV] trial={trial_id:02d} lr={lr:g} dropout={dropout:.1f} "
                    f"best_val={summary['best_val_mrr']:.6f} "
                    f"epoch={summary['best_epoch']}"
                )

            trial_rows.append({
                "trial_id": summary["trial_id"],
                "lr": summary["lr"],
                "dropout": summary["dropout"],
                "best_val_mrr": summary["best_val_mrr"],
                "best_epoch": summary["best_epoch"],
                "seconds": summary["seconds"],
            })

    # Selection rule: highest validation MRR, then earlier best epoch,
    # then lower LR, then lower dropout for deterministic tie-breaking.
    trial_rows.sort(
        key=lambda r: (
            -float(r["best_val_mrr"]),
            int(r["best_epoch"]),
            float(r["lr"]),
            float(r["dropout"]),
        )
    )
    best = trial_rows[0]
    selected_cfg = dict(base_cfg)
    selected_cfg["lr"] = float(best["lr"])
    selected_cfg["dropout"] = float(best["dropout"])

    write_csv(
        out_root / "dev_hpo_trials.csv",
        sorted(trial_rows, key=lambda r: int(r["trial_id"])),
        ["trial_id", "lr", "dropout", "best_val_mrr", "best_epoch", "seconds"],
    )
    save_json(
        out_root / "selected_random_init_config.json",
        {
            "selection_benchmark_seed": DEV_BENCHMARK_SEED,
            "selection_training_seed": DEV_TRAINING_SEED,
            "selection_metric": "validation MRR",
            "test_used_for_selection": False,
            "selected_trial": best,
            "selected_config": selected_cfg,
        },
    )

    print()
    print("[SELECTED RANDOM-INIT CONFIG]")
    print(
        f"lr={selected_cfg['lr']:g}, dropout={selected_cfg['dropout']}, "
        f"dev val MRR={best['best_val_mrr']:.6f}, epoch={best['best_epoch']}"
    )

    # ------------------------------------------------------------------
    # Phase B: freeze config and evaluate the 10 final paired runs.
    # ------------------------------------------------------------------
    print()
    print("=" * 78)
    print("PHASE B: FROZEN RANDOM-INIT CONFIG ON 5x2 FINAL RUNS")
    print("=" * 78)

    run_rows = []
    for b in BENCHMARK_SEEDS:
        data = load_kg(data_root / f"seed_{b}")

        for t in TRAINING_SEEDS:
            out_dir = (
                out_root / "final_runs" /
                f"benchmark_{b}" / f"train_{t}" / "CE-RGCN-B-random-tuned"
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = out_dir / "metrics.json"

            if metrics_path.is_file() and not args.force:
                obj = load_json(metrics_path)
                random_metrics = obj["realistic"]
                best_val = float(obj["training"]["best_val_mrr"])
                best_epoch = int(obj["training"]["best_epoch"])
                print(
                    f"[SKIP] benchmark={b} train={t} "
                    f"random MRR={random_metrics['MRR']:.6f}"
                )
            else:
                model = build_random_model(
                    data, selected_cfg, t, device, build_model, set_seed
                )
                t0 = time.perf_counter()
                training = train_model(model, data, selected_cfg, t)
                elapsed = time.perf_counter() - t0

                random_metrics = realistic_test_metrics(
                    model,
                    data,
                    int(selected_cfg.get("eval_batch_size", 32)),
                )
                best_val = float(training["best_val_mrr"])
                best_epoch = int(training["best_epoch"])

                save_json(
                    out_dir / "metrics.json",
                    {
                        "realistic": random_metrics,
                        "training": {
                            "best_val_mrr": best_val,
                            "best_epoch": best_epoch,
                            "seconds": elapsed,
                        },
                        "selected_random_init_config": selected_cfg,
                    },
                )
                save_json(out_dir / "training_history.json", training["history"])
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            warm_model, warm_cfg = load_warm_model(
                warm_root, b, t, data, device, build_model
            )
            warm_metrics = realistic_test_metrics(
                warm_model,
                data,
                int(warm_cfg.get("eval_batch_size", 32)),
            )
            del warm_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

            diff = float(warm_metrics["MRR"] - random_metrics["MRR"])
            run_rows.append({
                "benchmark_seed": b,
                "training_seed": t,
                "selected_random_lr": selected_cfg["lr"],
                "selected_random_dropout": selected_cfg["dropout"],
                "random_tuned_mrr": random_metrics["MRR"],
                "warm_start_mrr": warm_metrics["MRR"],
                "warm_minus_random_tuned": diff,
                "random_best_val_mrr": best_val,
                "random_best_epoch": best_epoch,
            })

            print(
                f"[RUN] benchmark={b} train={t} "
                f"random={random_metrics['MRR']:.6f} "
                f"warm={warm_metrics['MRR']:.6f} "
                f"warm-random={diff:+.6f}"
            )

    write_csv(
        out_root / "run_level_results.csv",
        run_rows,
        [
            "benchmark_seed", "training_seed",
            "selected_random_lr", "selected_random_dropout",
            "random_tuned_mrr", "warm_start_mrr",
            "warm_minus_random_tuned",
            "random_best_val_mrr", "random_best_epoch",
        ],
    )

    random_vals = [float(r["random_tuned_mrr"]) for r in run_rows]
    warm_vals = [float(r["warm_start_mrr"]) for r in run_rows]
    diffs = [float(r["warm_minus_random_tuned"]) for r in run_rows]

    graph_rows = []
    graph_diffs = []
    for b in BENCHMARK_SEEDS:
        br = [r for r in run_rows if int(r["benchmark_seed"]) == b]
        random_g = mean([float(r["random_tuned_mrr"]) for r in br])
        warm_g = mean([float(r["warm_start_mrr"]) for r in br])
        diff_g = warm_g - random_g
        graph_diffs.append(diff_g)
        graph_rows.append({
            "benchmark_seed": b,
            "graph_random_tuned_mrr": random_g,
            "graph_warm_start_mrr": warm_g,
            "graph_warm_minus_random_tuned": diff_g,
        })

    lo, hi = graph_bootstrap_ci(
        graph_diffs,
        args.bootstrap,
        args.bootstrap_seed,
    )

    summary = {
        "selected_random_init_lr": selected_cfg["lr"],
        "selected_random_init_dropout": selected_cfg["dropout"],
        "development_best_val_mrr": best["best_val_mrr"],
        "development_best_epoch": best["best_epoch"],
        "random_tuned_mrr_mean": mean(random_vals),
        "random_tuned_mrr_sd": sd(random_vals),
        "warm_start_mrr_mean": mean(warm_vals),
        "warm_start_mrr_sd": sd(warm_vals),
        "warm_minus_random_mean": mean(diffs),
        "warm_minus_random_sd": sd(diffs),
        "run_wins_warm": sum(1 for x in diffs if x > 0),
        "run_losses_warm": sum(1 for x in diffs if x < 0),
        "run_ties": sum(1 for x in diffs if x == 0),
        "run_rank_biserial": rank_biserial(diffs),
        "graph_mean_warm_minus_random": mean(graph_diffs),
        "graph_bootstrap_95ci_low": lo,
        "graph_bootstrap_95ci_high": hi,
        "graph_wins_warm": sum(1 for x in graph_diffs if x > 0),
        "graph_losses_warm": sum(1 for x in graph_diffs if x < 0),
        "graph_ties": sum(1 for x in graph_diffs if x == 0),
        "independent_graphs": len(graph_diffs),
    }
    save_json(out_root / "aggregate_summary.json", summary)
    write_csv(
        out_root / "aggregate_summary.csv",
        [summary],
        list(summary.keys()),
    )
    write_csv(
        out_root / "graph_level_results.csv",
        graph_rows,
        [
            "benchmark_seed",
            "graph_random_tuned_mrr",
            "graph_warm_start_mrr",
            "graph_warm_minus_random_tuned",
        ],
    )

    save_json(
        out_root / "protocol.json",
        {
            "experiment": "random-init CE-RGCN-B validation-only mini-HPO",
            "development_benchmark_seed": DEV_BENCHMARK_SEED,
            "development_training_seed": DEV_TRAINING_SEED,
            "learning_rate_grid": LR_GRID,
            "dropout_grid": DROPOUT_GRID,
            "selection_metric": "validation MRR",
            "test_used_for_hpo_selection": False,
            "final_benchmark_seeds": BENCHMARK_SEEDS,
            "final_training_seeds": TRAINING_SEEDS,
            "independent_unit": "benchmark graph",
            "random_initialization_seeded_before_model_construction": True,
            "ranking": "realistic average rank for exact score ties",
            "warm_result_root": str(warm_root),
        },
    )

    print()
    print("=" * 78)
    print("[PASS] RANDOM-INIT CE-RGCN-B TUNING COMPLETE")
    print("=" * 78)
    print("Selected LR      :", selected_cfg["lr"])
    print("Selected dropout :", selected_cfg["dropout"])
    print("Random tuned MRR : "
          f"{summary['random_tuned_mrr_mean']:.6f} +/- "
          f"{summary['random_tuned_mrr_sd']:.6f}")
    print("Warm-start MRR   : "
          f"{summary['warm_start_mrr_mean']:.6f} +/- "
          f"{summary['warm_start_mrr_sd']:.6f}")
    print("Warm - random    : "
          f"{summary['warm_minus_random_mean']:+.6f}")
    print("Graph wins       : "
          f"{summary['graph_wins_warm']}/"
          f"{summary['independent_graphs']}")
    print()
    print("Please provide:")
    print(" ", out_root / "dev_hpo_trials.csv")
    print(" ", out_root / "aggregate_summary.csv")
    print(" ", out_root / "graph_level_results.csv")
    print(" ", out_root / "run_level_results.csv")


if __name__ == "__main__":
    main()
