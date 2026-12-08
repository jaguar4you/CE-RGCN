from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from kgdata import load_kg
from models import build_model
from engine import device_from_arg, train_model, final_metrics, save_json, save_checkpoint, set_seed

BASELINES = ["TransE","DistMult","ComplEx","RotatE","R-GCN","CompGCN","ConvE","TuckER"]
CE_VARIANTS = ["CE-RGCN","CE-RGCN-B"]
ALL_MODELS = BASELINES + CE_VARIANTS


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_selected_configs(path):
    obj = load_json(path)
    return {m: obj["models"][m]["best_config"] for m in obj["models"]}, obj


def validate_protocol(data_root, protocol, cfgs):
    missing = []
    for seed in protocol["benchmark_seeds"]:
        d = Path(data_root) / f"seed_{seed}"
        for fn in ("entities.tsv","relations.tsv","train.tsv","validation.tsv","test.tsv"):
            if not (d / fn).exists():
                missing.append(str(d / fn))
    if missing:
        raise FileNotFoundError("Missing experiment data files:\n" + "\n".join(missing[:20]))
    for m in ALL_MODELS:
        if m not in cfgs:
            raise KeyError(f"Missing selected configuration for {m}")
    cd = int(cfgs["ComplEx"]["dim"])
    if cd != int(cfgs["CE-RGCN"]["dim"]) or cd != int(cfgs["CE-RGCN-B"]["dim"]):
        raise ValueError("ComplEx and CE-RGCN dimensions must match for exact warm start.")


def run_and_save(name, data, cfg, seed, device, out, pretrained=None, force=False):
    out.mkdir(parents=True, exist_ok=True)
    metrics_file = out / "metrics.json"
    ckpt_file = out / "checkpoint.pt"

    if metrics_file.exists() and ckpt_file.exists() and not force:
        print(f"[skip] {out} already complete", flush=True)
        ck = torch.load(ckpt_file, map_location=device, weights_only=False)
        model = build_model(name, data.num_entities, data.num_relations, cfg, pretrained=pretrained).to(device)
        model.load_state_dict(ck["state_dict"])
        return model

    set_seed(seed)
    model = build_model(name, data.num_entities, data.num_relations, cfg, pretrained=pretrained).to(device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    training = train_model(model, data, cfg, seed)
    train_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    metrics = final_metrics(model, data, int(cfg.get("eval_batch_size", 32)))
    evaluation_seconds = time.perf_counter() - t1

    evaluated_rank_queries = 4 * len(data.test)  # 2 protocols x head/tail
    eval_qps = evaluated_rank_queries / max(evaluation_seconds, 1e-12)

    peak = float(torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0

    metrics["training"] = {
        "best_val_mrr": training["best_val_mrr"],
        "best_epoch": training["best_epoch"],
        "seconds": train_seconds,
        "peak_gpu_gb": peak,
    }
    metrics["evaluation"] = {
        "seconds": evaluation_seconds,
        "rank_query_evaluations": evaluated_rank_queries,
        "rank_query_evaluations_per_second": eval_qps,
    }
    metrics["run"] = {"training_seed": seed, "model": name}

    save_json(metrics_file, metrics)
    save_json(out / "training_history.json", training["history"])
    save_json(out / "config.json", cfg)
    save_checkpoint(out / "checkpoint.pt", model, cfg, {"metrics": metrics})

    print(
        f"[{name}] test MRR={metrics['unconstrained']['MRR']:.6f} "
        f"type-MRR={metrics['type_constrained']['MRR']:.6f} "
        f"epoch={training['best_epoch']} time={train_seconds:.1f}s",
        flush=True,
    )
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--config", default="config/selected_configs.json")
    ap.add_argument("--out", default="results/main")
    ap.add_argument("--models", nargs="*", default=ALL_MODELS)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = device_from_arg(args.device)
    cfgs, snapshot = load_selected_configs(args.config)
    protocol = snapshot["protocol"]
    validate_protocol(args.data_root, protocol, cfgs)

    requested = list(dict.fromkeys(args.models))
    unknown = [m for m in requested if m not in ALL_MODELS]
    if unknown:
        raise KeyError(f"Unknown models: {unknown}")

    print("device:", device, flush=True)
    print("benchmark seeds:", protocol["benchmark_seeds"], flush=True)
    print("training seeds:", protocol["training_seeds"], flush=True)
    print("requested models:", requested, flush=True)
    print("Selected HPO configurations are frozen.", flush=True)

    for bseed in protocol["benchmark_seeds"]:
        data_path = Path(args.data_root) / f"seed_{bseed}"
        data = load_kg(data_path)

        for tseed in protocol["training_seeds"]:
            run_root = Path(args.out) / f"benchmark_{bseed}" / f"train_{tseed}"
            run_root.mkdir(parents=True, exist_ok=True)
            print(
                f"\n============================================================\n"
                f"benchmark_seed={bseed} training_seed={tseed}\n"
                f"============================================================",
                flush=True,
            )

            need_complex = any(m in requested for m in ("ComplEx","CE-RGCN","CE-RGCN-B"))
            complex_model = None
            complex_export = None

            if need_complex:
                complex_model = run_and_save(
                    "ComplEx", data, cfgs["ComplEx"], tseed, device,
                    run_root / "ComplEx", force=args.force
                )
                complex_model.eval()
                complex_export = {k: v.detach().cpu() for k, v in complex_model.export_complex().items()}

            for name in CE_VARIANTS:
                if name not in requested:
                    continue
                set_seed(tseed)
                probe = build_model(
                    name, data.num_entities, data.num_relations,
                    cfgs[name], pretrained=complex_export
                ).to(device)
                err = probe.identity_error(data, complex_model, 1024)
                del probe
                if err >= 1e-6:
                    raise RuntimeError(
                        f"{name} identity-start error {err:.6e} "
                        f"for benchmark={bseed}, training_seed={tseed}"
                    )

                run_and_save(
                    name, data, cfgs[name], tseed, device,
                    run_root / name, pretrained=complex_export, force=args.force
                )
                mp = run_root / name / "metrics.json"
                met = load_json(mp)
                met["identity_start_max_abs_error"] = err
                save_json(mp, met)
                print(f"[{name}] identity_error={err:.3e}", flush=True)

            for name in BASELINES:
                if name == "ComplEx" or name not in requested:
                    continue
                run_and_save(
                    name, data, cfgs[name], tseed, device,
                    run_root / name, force=args.force
                )

            save_json(
                run_root / "replicate_manifest.json",
                {
                    "benchmark_seed": bseed,
                    "training_seed": tseed,
                    "models_requested": requested,
                    "data_path": str(data_path),
                },
            )

    print("\nALL REQUESTED PAIRED RUNS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
