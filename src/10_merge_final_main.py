from pathlib import Path
import json
import shutil


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]

ORIGINAL_MODELS = [
    "TransE",
    "DistMult",
    "RotatE",
    "R-GCN",
    "ConvE",
]

CONVERGED_MODELS = [
    "ComplEx",
    "CompGCN",
    "TuckER",
    "CE-RGCN",
    "CE-RGCN-B",
]


def main():

    original_root = Path("results/main")
    converged_root = Path("results/main_converged")
    final_root = Path("results/final_main")

    final_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    missing = []

    for bseed in BENCHMARK_SEEDS:

        for tseed in TRAINING_SEEDS:

            dst_run = (
                final_root
                / f"benchmark_{bseed}"
                / f"train_{tseed}"
            )

            dst_run.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Models whose original main results remain valid
            for model in ORIGINAL_MODELS:

                src = (
                    original_root
                    / f"benchmark_{bseed}"
                    / f"train_{tseed}"
                    / model
                    / "metrics.json"
                )

                dst = (
                    dst_run
                    / model
                    / "metrics.json"
                )

                if not src.exists():
                    missing.append(str(src))
                    continue

                dst.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                shutil.copy2(
                    src,
                    dst,
                )

            # Models replaced by convergence-corrected results
            for model in CONVERGED_MODELS:

                src = (
                    converged_root
                    / f"benchmark_{bseed}"
                    / f"train_{tseed}"
                    / model
                    / "metrics.json"
                )

                dst = (
                    dst_run
                    / model
                    / "metrics.json"
                )

                if not src.exists():
                    missing.append(str(src))
                    continue

                dst.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                shutil.copy2(
                    src,
                    dst,
                )

            manifest = {
                "benchmark_seed": bseed,
                "training_seed": tseed,
                "original_models": ORIGINAL_MODELS,
                "convergence_corrected_models":
                    CONVERGED_MODELS,
            }

            (
                dst_run
                / "final_manifest.json"
            ).write_text(
                json.dumps(
                    manifest,
                    indent=2,
                ),
                encoding="utf-8",
            )

    if missing:

        print()
        print("=" * 60)
        print("ERROR: MISSING RESULTS")
        print("=" * 60)

        for path in missing:
            print(path)

        print()
        print(
            f"Total missing files: "
            f"{len(missing)}"
        )

        raise SystemExit(1)

    print()
    print("=" * 60)
    print("FINAL MAIN RESULT MERGE COMPLETED")
    print("=" * 60)

    print(
        "Original results:",
        ORIGINAL_MODELS,
    )

    print(
        "Convergence-corrected results:",
        CONVERGED_MODELS,
    )

    print()
    print(
        "Output:",
        final_root,
    )

    print(
        "Expected result count:",
        10 * 10,
        "model-runs",
    )


if __name__ == "__main__":
    main()