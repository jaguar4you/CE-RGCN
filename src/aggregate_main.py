from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

MODELS = ["TransE","DistMult","ComplEx","RotatE","R-GCN","CompGCN","ConvE","TuckER","CE-RGCN","CE-RGCN-B"]
PRIMARY = ["CE-RGCN","CE-RGCN-B"]
BASELINES = [m for m in MODELS if m not in PRIMARY]


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def mean_sd(x):
    a = np.asarray(x, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def bootstrap_paired_mean_ci(d, n_boot=20000, seed=20261016):
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def rank_biserial_paired(d):
    d = np.asarray(d, dtype=float)
    nz = d[d != 0]
    if len(nz) == 0:
        return 0.0
    absd = np.abs(nz)
    order = np.argsort(absd)
    ranks = np.empty(len(nz), dtype=float)
    i = 0
    while i < len(nz):
        j = i + 1
        while j < len(nz) and absd[order[j]] == absd[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    wpos = ranks[nz > 0].sum()
    wneg = ranks[nz < 0].sum()
    denom = wpos + wneg
    return float((wpos - wneg) / denom) if denom else 0.0


def write_csv(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-root", default="results/main")
    ap.add_argument("--out", default="results/statistics")
    args = ap.parse_args()

    root = Path(args.main_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    for bdir in sorted(root.glob("benchmark_*")):
        bseed = int(bdir.name.split("_", 1)[1])
        for tdir in sorted(bdir.glob("train_*")):
            tseed = int(tdir.name.split("_", 1)[1])
            for model in MODELS:
                mp = tdir / model / "metrics.json"
                if not mp.exists():
                    continue
                m = load_json(mp)
                runs.append({
                    "benchmark_seed": bseed,
                    "training_seed": tseed,
                    "model": model,
                    "MRR": m["unconstrained"]["MRR"],
                    "Hits@1": m["unconstrained"]["Hits@1"],
                    "Hits@3": m["unconstrained"]["Hits@3"],
                    "Hits@10": m["unconstrained"]["Hits@10"],
                    "MeanRank": m["unconstrained"]["MeanRank"],
                    "type_MRR": m["type_constrained"]["MRR"],
                    "type_Hits@10": m["type_constrained"]["Hits@10"],
                    "parameters": m["parameters"],
                    "best_val_mrr": m["training"]["best_val_mrr"],
                    "best_epoch": m["training"]["best_epoch"],
                    "training_seconds": m["training"]["seconds"],
                    "peak_gpu_gb": m["training"]["peak_gpu_gb"],
                    "evaluation_seconds": m.get("evaluation", {}).get("seconds", float("nan")),
                    "evaluation_qps": m.get("evaluation", {}).get("rank_query_evaluations_per_second", float("nan")),
                    "identity_error": m.get("identity_start_max_abs_error", float("nan")),
                })

    write_csv(out / "run_level_metrics.csv", runs)

    by_model = defaultdict(list)
    for r in runs:
        by_model[r["model"]].append(r)

    completeness = []
    for model in MODELS:
        n = len(by_model[model])
        completeness.append({"model": model, "completed_runs": n, "expected_runs": 10, "complete": n == 10})
    write_csv(out / "completeness.csv", completeness)

    aggregate_rows = []
    for model in MODELS:
        rows = by_model[model]
        if not rows:
            continue
        agg = {"model": model, "n": len(rows)}
        for metric in ("MRR","Hits@1","Hits@3","Hits@10","type_MRR"):
            vals = [float(r[metric]) for r in rows]
            mu, sd = mean_sd(vals)
            agg[f"{metric}_mean"] = mu
            agg[f"{metric}_sd"] = sd
            agg[f"{metric}_median"] = float(np.median(vals))
        agg["parameters"] = int(round(np.mean([r["parameters"] for r in rows])))
        agg["training_seconds_mean"] = float(np.mean([r["training_seconds"] for r in rows]))
        agg["peak_gpu_gb_mean"] = float(np.mean([r["peak_gpu_gb"] for r in rows]))
        agg["best_epoch_mean"] = float(np.mean([r["best_epoch"] for r in rows if r["best_epoch"] is not None]))
        aggregate_rows.append(agg)
    write_csv(out / "aggregate_metrics.csv", aggregate_rows)

    family_rows = []
    for bdir in sorted(root.glob("benchmark_*")):
        bseed = int(bdir.name.split("_", 1)[1])
        for tdir in sorted(bdir.glob("train_*")):
            tseed = int(tdir.name.split("_", 1)[1])
            for model in MODELS:
                mp = tdir / model / "metrics.json"
                if not mp.exists():
                    continue
                m = load_json(mp)
                for fam, vals in m["unconstrained"].get("per_family", {}).items():
                    family_rows.append({
                        "benchmark_seed": bseed,
                        "training_seed": tseed,
                        "model": model,
                        "family": fam,
                        "MRR": vals["MRR"],
                        "Hits@1": vals["Hits@1"],
                        "Hits@3": vals["Hits@3"],
                        "Hits@10": vals["Hits@10"],
                    })
    write_csv(out / "run_level_family_metrics.csv", family_rows)

    grouped = defaultdict(list)
    for r in family_rows:
        grouped[(r["model"], r["family"])].append(r)
    fam_agg = []
    for (model, fam), rows in sorted(grouped.items()):
        vals = [float(r["MRR"]) for r in rows]
        mu, sd = mean_sd(vals)
        fam_agg.append({
            "model": model,
            "family": fam,
            "n": len(vals),
            "MRR_mean": mu,
            "MRR_sd": sd,
            "MRR_median": float(np.median(vals)),
        })
    write_csv(out / "aggregate_family_metrics.csv", fam_agg)

    pair_map = defaultdict(dict)
    for r in runs:
        pair_map[(r["benchmark_seed"], r["training_seed"])][r["model"]] = r

    tests = []
    for proposed in PRIMARY:
        for baseline in BASELINES:
            pairs = []
            for _, d in sorted(pair_map.items()):
                if proposed in d and baseline in d:
                    pairs.append((float(d[proposed]["MRR"]), float(d[baseline]["MRR"])))
            if len(pairs) != 10:
                continue
            a = np.array([x for x, _ in pairs], dtype=float)
            b = np.array([y for _, y in pairs], dtype=float)
            diff = a - b
            try:
                w = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", method="auto")
                stat, p = float(w.statistic), float(w.pvalue)
            except ValueError:
                stat, p = 0.0, 1.0
            lo, hi = bootstrap_paired_mean_ci(diff)
            tests.append({
                "proposed": proposed,
                "baseline": baseline,
                "n_pairs": 10,
                "proposed_MRR_mean": float(a.mean()),
                "baseline_MRR_mean": float(b.mean()),
                "paired_mean_difference": float(diff.mean()),
                "bootstrap_95CI_low": lo,
                "bootstrap_95CI_high": hi,
                "wilcoxon_statistic": stat,
                "wilcoxon_p_two_sided": p,
                "rank_biserial_effect_size": rank_biserial_paired(diff),
            })
    write_csv(out / "pairwise_tests.csv", tests)

    print("\n=== COMPLETENESS ===")
    for r in completeness:
        print(f"{r['model']:<10} {r['completed_runs']:>2}/10 {'PASS' if r['complete'] else 'INCOMPLETE'}")

    print("\n=== AGGREGATE MRR ===")
    for r in sorted(aggregate_rows, key=lambda x: x["MRR_mean"], reverse=True):
        print(f"{r['model']:<10} {r['MRR_mean']:.6f} +/- {r['MRR_sd']:.6f}")

    if all(r["complete"] for r in completeness):
        print("\nALL 10-MODEL PAIRED RESULTS ARE COMPLETE")
    else:
        print("\nRESULT SET IS INCOMPLETE")

    print(f"\nStatistics written to: {out}")


if __name__ == "__main__":
    main()
