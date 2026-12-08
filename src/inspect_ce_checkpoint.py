from pathlib import Path
import csv
import json
import torch


TARGETS = [
    (
        "ComplEx",
        Path(
            "results/main_converged/"
            "benchmark_101/train_17/"
            "ComplEx/checkpoint.pt"
        ),
    ),
    (
        "CE-RGCN",
        Path(
            "results/main_converged/"
            "benchmark_101/train_17/"
            "CE-RGCN/checkpoint.pt"
        ),
    ),
    (
        "CE-RGCN-B",
        Path(
            "results/main_converged/"
            "benchmark_101/train_17/"
            "CE-RGCN-B/checkpoint.pt"
        ),
    ),
]

NUM_ENTITIES = 1923
NUM_RELATIONS = 23
NUM_ENCODER_RELATIONS = 46


def get_state_dict(checkpoint):
    if (
        isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
    ):
        return checkpoint["state_dict"]

    if isinstance(checkpoint, dict):
        tensor_values = [
            v
            for v in checkpoint.values()
            if torch.is_tensor(v)
        ]

        if tensor_values:
            return checkpoint

    raise RuntimeError(
        "No state_dict could be found "
        "in the checkpoint."
    )


def classify(shape):

    if len(shape) == 0:
        return "scalar"

    first = shape[0]

    if first == NUM_ENTITIES:
        return "entity_candidate"

    if first == NUM_RELATIONS:
        return "relation_candidate"

    if first == NUM_ENCODER_RELATIONS:
        return "encoder_relation_candidate"

    return "other"


def main():

    output_dir = Path(
        "results/mechanism/preflight"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    summary = {}

    print("=" * 76)
    print("CE-RGCN CHECKPOINT PREFLIGHT")
    print("=" * 76)

    for model_name, path in TARGETS:

        print()
        print("=" * 76)
        print(model_name)
        print("=" * 76)
        print("checkpoint:", path)

        if not path.exists():
            raise FileNotFoundError(
                f"Missing checkpoint: {path}"
            )

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        print(
            "checkpoint type:",
            type(checkpoint).__name__,
        )

        if isinstance(checkpoint, dict):
            print(
                "checkpoint top-level keys:",
                list(checkpoint.keys()),
            )

        state = get_state_dict(
            checkpoint
        )

        entity_keys = []
        relation_keys = []
        encoder_relation_keys = []

        print()
        print(
            f"{'KEY':55s} "
            f"{'SHAPE':25s} "
            f"CLASS"
        )

        print("-" * 110)

        for key, value in state.items():

            if not torch.is_tensor(value):
                continue

            shape = tuple(
                value.shape
            )

            category = classify(
                shape
            )

            print(
                f"{key:55s} "
                f"{str(shape):25s} "
                f"{category}"
            )

            rows.append(
                {
                    "model":
                        model_name,
                    "key":
                        key,
                    "shape":
                        str(shape),
                    "dtype":
                        str(value.dtype),
                    "numel":
                        value.numel(),
                    "category":
                        category,
                }
            )

            if category == "entity_candidate":
                entity_keys.append(
                    key
                )

            elif category == "relation_candidate":
                relation_keys.append(
                    key
                )

            elif (
                category
                == "encoder_relation_candidate"
            ):
                encoder_relation_keys.append(
                    key
                )

        summary[model_name] = {
            "entity_candidate_keys":
                entity_keys,
            "relation_candidate_keys":
                relation_keys,
            "encoder_relation_candidate_keys":
                encoder_relation_keys,
            "total_state_tensors":
                sum(
                    1
                    for v in state.values()
                    if torch.is_tensor(v)
                ),
        }

        print()
        print(
            "ENTITY CANDIDATES:",
            entity_keys,
        )

        print(
            "RELATION CANDIDATES:",
            relation_keys,
        )

        print(
            "ENCODER RELATION CANDIDATES:",
            encoder_relation_keys,
        )

    csv_path = (
        output_dir
        / "checkpoint_state_keys.csv"
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "key",
                "shape",
                "dtype",
                "numel",
                "category",
            ],
        )

        writer.writeheader()
        writer.writerows(
            rows
        )

    json_path = (
        output_dir
        / "checkpoint_state_summary.json"
    )

    json_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 76)
    print("PREFLIGHT COMPLETED")
    print("=" * 76)

    print(
        "CSV:",
        csv_path,
    )

    print(
        "JSON:",
        json_path,
    )


if __name__ == "__main__":
    main()