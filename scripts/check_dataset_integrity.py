from pathlib import Path
import json

root = Path("data")
seeds = [101, 211, 307, 401, 503, 701]

required = [
    "entities.tsv",
    "relations.tsv",
    "train.tsv",
    "validation.tsv",
    "test.tsv",
    "metadata.json",
]

for seed in seeds:
    d = root / f"seed_{seed}"

    print()
    print("=" * 70)
    print(f"seed_{seed}")
    print("=" * 70)

    for name in required:
        p = d / name

        if not p.exists():
            print(f"[MISSING] {name}")
            continue

        if p.suffix == ".tsv":
            with p.open("r", encoding="utf-8") as f:
                n = sum(1 for line in f if line.strip())

            print(f"{name:<16} lines={n}")
        else:
            print(f"{name:<16} OK")

    meta = d / "metadata.json"

    if meta.exists():
        obj = json.loads(meta.read_text(encoding="utf-8"))
        print("metadata =", obj)
