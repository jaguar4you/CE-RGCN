from pathlib import Path

from kgdata import load_kg
from engine import device_from_arg, set_seed, save_json
from models import build_model
from run_main_paired import run_and_save, load_json


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]


def main():

    device = device_from_arg("auto")

    selected = load_json(
        "config/selected_configs.json"
    )

    configs = {}

    # Baselines affected by the convergence audit
    for name in [
        "ComplEx",
        "CompGCN",
        "TuckER",
    ]:
        cfg = dict(
            selected["models"][name]["best_config"]
        )
        cfg["max_epochs"] = 1000
        configs[name] = cfg

    # CE variants: use the best configurations obtained
    # from the converged ComplEx re-HPO.
    configs["CE-RGCN"] = load_json(
        "results/hpo_converged/"
        "CE-RGCN/best_config.json"
    )

    configs["CE-RGCN-B"] = load_json(
        "results/hpo_converged/"
        "CE-RGCN-B/best_config.json"
    )

    configs["CE-RGCN"]["max_epochs"] = 1000
    configs["CE-RGCN-B"]["max_epochs"] = 1000

    complex_dim = int(
        configs["ComplEx"]["dim"]
    )

    if int(configs["CE-RGCN"]["dim"]) != complex_dim:
        raise RuntimeError(
            "ComplEx and CE-RGCN dimensions differ."
        )

    if int(configs["CE-RGCN-B"]["dim"]) != complex_dim:
        raise RuntimeError(
            "ComplEx and CE-RGCN-B dimensions differ."
        )

    print("=" * 60)
    print("CONVERGENCE-CORRECTED PAIRED RUNS")
    print("=" * 60)

    print(
        "benchmark seeds:",
        BENCHMARK_SEEDS
    )

    print(
        "training seeds:",
        TRAINING_SEEDS
    )

    print(
        "models:",
        [
            "ComplEx",
            "CompGCN",
            "TuckER",
            "CE-RGCN",
            "CE-RGCN-B",
        ]
    )

    print("device:", device)

    out_root = Path(
        "results/main_converged"
    )

    data_root = Path(
        "data"
    )

    for bseed in BENCHMARK_SEEDS:

        data = load_kg(
            data_root / f"seed_{bseed}"
        )

        for tseed in TRAINING_SEEDS:

            print()
            print("=" * 60)
            print(
                f"benchmark_seed={bseed} "
                f"training_seed={tseed}"
            )
            print("=" * 60)

            run_root = (
                out_root
                / f"benchmark_{bseed}"
                / f"train_{tseed}"
            )

            run_root.mkdir(
                parents=True,
                exist_ok=True,
            )

            # ------------------------------------------------
            # 1. Converged ComplEx
            # ------------------------------------------------

            complex_model = run_and_save(
                "ComplEx",
                data,
                configs["ComplEx"],
                tseed,
                device,
                run_root / "ComplEx",
            )

            complex_model.eval()

            complex_export = {
                k: v.detach().cpu()
                for k, v
                in complex_model
                .export_complex()
                .items()
            }

            # ------------------------------------------------
            # 2. CE-RGCN variants
            # ------------------------------------------------

            for name in [
                "CE-RGCN",
                "CE-RGCN-B",
            ]:

                set_seed(tseed)

                probe = build_model(
                    name,
                    data.num_entities,
                    data.num_relations,
                    configs[name],
                    pretrained=complex_export,
                ).to(device)

                identity_error = (
                    probe.identity_error(
                        data,
                        complex_model,
                        1024,
                    )
                )

                del probe

                print(
                    f"[{name}] "
                    f"identity_error="
                    f"{identity_error:.3e}"
                )

                if identity_error >= 1e-6:
                    raise RuntimeError(
                        f"{name}: invalid "
                        f"identity-start "
                        f"{identity_error:.6e}"
                    )

                run_and_save(
                    name,
                    data,
                    configs[name],
                    tseed,
                    device,
                    run_root / name,
                    pretrained=complex_export,
                )

                metrics_path = (
                    run_root
                    / name
                    / "metrics.json"
                )

                metrics = load_json(
                    metrics_path
                )

                metrics[
                    "identity_start_max_abs_error"
                ] = identity_error

                save_json(
                    metrics_path,
                    metrics,
                )

            # ------------------------------------------------
            # 3. Other affected baselines
            # ------------------------------------------------

            for name in [
                "CompGCN",
                "TuckER",
            ]:

                run_and_save(
                    name,
                    data,
                    configs[name],
                    tseed,
                    device,
                    run_root / name,
                )

            save_json(
                run_root
                / "replicate_manifest.json",
                {
                    "benchmark_seed":
                        bseed,
                    "training_seed":
                        tseed,
                    "models": [
                        "ComplEx",
                        "CompGCN",
                        "TuckER",
                        "CE-RGCN",
                        "CE-RGCN-B",
                    ],
                    "max_epochs":
                        1000,
                    "complEx_warm_start":
                        True,
                },
            )

    print()
    print("=" * 60)
    print(
        "ALL CONVERGENCE-CORRECTED "
        "PAIRED RUNS COMPLETED"
    )
    print("=" * 60)


if __name__ == "__main__":
    main()
