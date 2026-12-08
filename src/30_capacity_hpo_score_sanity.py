from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch


ROOT = Path.cwd()
HPO_ROOT = ROOT / "results" / "capacity_matched_controls" / "hpo"
DATA_PATH = Path("data/seed_701")

TRAIN_SEED = 31027

CONTROLS = [
    "R-GCN-PM-B",
    "CompGCN-PM-B",
    "R-GCN-PM-F",
    "CompGCN-PM-F",
]


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2),
        encoding="utf-8",
    )


def finite_history(history):
    for row in history:
        if "train_loss" in row:
            if not math.isfinite(float(row["train_loss"])):
                return False

        if "val_mrr" in row:
            if not math.isfinite(float(row["val_mrr"])):
                return False

    return True


def inspect_scores(model, data, device, batch_size=32):

    model.eval()

    triples = data.valid

    total_queries = 0
    rank1_queries = 0
    tied_target_queries = 0
    zero_spread_queries = 0

    nonfinite_score_values = 0
    nonfinite_target_queries = 0

    max_tie_count = 0

    score_abs_max = 0.0

    cache = model.encode(data)

    with torch.no_grad():

        # -------------------------------------------------
        # Tail queries
        # -------------------------------------------------

        for start in range(0, len(triples), batch_size):

            x = triples[
                start:start + batch_size
            ].to(device)

            h = x[:, 0]
            r = x[:, 1]
            t = x[:, 2]

            scores = model.score_all_tails(
                h,
                r,
                cache,
            )

            target = scores[
                torch.arange(
                    len(x),
                    device=device,
                ),
                t,
            ].clone()

            nonfinite_score_values += int(
                (~torch.isfinite(scores))
                .sum()
                .item()
            )

            nonfinite_target_queries += int(
                (~torch.isfinite(target))
                .sum()
                .item()
            )

            finite_values = scores[
                torch.isfinite(scores)
            ]

            if finite_values.numel() > 0:
                score_abs_max = max(
                    score_abs_max,
                    float(
                        finite_values
                        .abs()
                        .max()
                        .item()
                    ),
                )

            # Raw-score collapse check.
            raw_std = torch.std(
                scores,
                dim=1,
                unbiased=False,
            )

            zero_spread_queries += int(
                (
                    torch.isfinite(raw_std)
                    &
                    (raw_std <= 1e-12)
                )
                .sum()
                .item()
            )

            # Match evaluator filtering.
            filtered = scores.clone()

            for i, (hh, rr, tt) in enumerate(
                x.detach().cpu().tolist()
            ):

                for entity in data.all_true_tails[
                    (hh, rr)
                ]:
                    if entity != tt:
                        filtered[
                            i,
                            entity,
                        ] = float("-inf")

            greater = (
                filtered
                >
                target[:, None]
            ).sum(dim=1)

            rank = 1 + greater

            rank1_queries += int(
                (rank == 1)
                .sum()
                .item()
            )

            # Number of candidates exactly tied with target.
            ties = (
                filtered
                ==
                target[:, None]
            ).sum(dim=1)

            tied_target_queries += int(
                (ties > 1)
                .sum()
                .item()
            )

            max_tie_count = max(
                max_tie_count,
                int(
                    ties.max().item()
                ),
            )

            total_queries += len(x)

        # -------------------------------------------------
        # Head queries
        # -------------------------------------------------

        for start in range(0, len(triples), batch_size):

            x = triples[
                start:start + batch_size
            ].to(device)

            h = x[:, 0]
            r = x[:, 1]
            t = x[:, 2]

            scores = model.score_all_heads(
                r,
                t,
                cache,
            )

            target = scores[
                torch.arange(
                    len(x),
                    device=device,
                ),
                h,
            ].clone()

            nonfinite_score_values += int(
                (~torch.isfinite(scores))
                .sum()
                .item()
            )

            nonfinite_target_queries += int(
                (~torch.isfinite(target))
                .sum()
                .item()
            )

            finite_values = scores[
                torch.isfinite(scores)
            ]

            if finite_values.numel() > 0:
                score_abs_max = max(
                    score_abs_max,
                    float(
                        finite_values
                        .abs()
                        .max()
                        .item()
                    ),
                )

            raw_std = torch.std(
                scores,
                dim=1,
                unbiased=False,
            )

            zero_spread_queries += int(
                (
                    torch.isfinite(raw_std)
                    &
                    (raw_std <= 1e-12)
                )
                .sum()
                .item()
            )

            filtered = scores.clone()

            for i, (hh, rr, tt) in enumerate(
                x.detach().cpu().tolist()
            ):

                for entity in data.all_true_heads[
                    (rr, tt)
                ]:
                    if entity != hh:
                        filtered[
                            i,
                            entity,
                        ] = float("-inf")

            greater = (
                filtered
                >
                target[:, None]
            ).sum(dim=1)

            rank = 1 + greater

            rank1_queries += int(
                (rank == 1)
                .sum()
                .item()
            )

            ties = (
                filtered
                ==
                target[:, None]
            ).sum(dim=1)

            tied_target_queries += int(
                (ties > 1)
                .sum()
                .item()
            )

            max_tie_count = max(
                max_tie_count,
                int(
                    ties.max().item()
                ),
            )

            total_queries += len(x)

    return {
        "queries":
            total_queries,

        "rank1_queries":
            rank1_queries,

        "rank1_rate":
            rank1_queries
            / total_queries,

        "tied_target_queries":
            tied_target_queries,

        "target_tie_rate":
            tied_target_queries
            / total_queries,

        "zero_spread_queries":
            zero_spread_queries,

        "zero_spread_rate":
            zero_spread_queries
            / total_queries,

        "max_target_tie_count":
            max_tie_count,

        "nonfinite_score_values":
            nonfinite_score_values,

        "nonfinite_target_queries":
            nonfinite_target_queries,

        "max_abs_finite_score":
            score_abs_max,
    }


def main():

    sys.path.insert(
        0,
        str(ROOT / "src"),
    )

    from kgdata import load_kg
    from models import build_model
    from engine import train_model, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable."
        )

    device = torch.device("cuda:0")

    selected = load_json(
        HPO_ROOT
        / "selected_controls.json"
    )

    data = load_kg(DATA_PATH)

    print("=" * 78)
    print("CAPACITY-HPO SELECTED SCORE SANITY AUDIT")
    print("=" * 78)
    print("benchmark_seed=701")
    print("training_seed=31027")
    print("test_metrics_computed=False")
    print()

    summary = {}

    all_selected_invalid = True

    for control in CONTROLS:

        item = selected[
            "controls"
        ][
            control
        ]

        base_model = item[
            "base_model"
        ]

        cfg = item[
            "best_config"
        ]

        expected_params = int(
            item[
                "parameters"
            ]
        )

        print("=" * 78)
        print(control)
        print("=" * 78)

        print(
            "selected_trial=",
            item["selected_trial"],
        )

        print(
            "reported_val_MRR=",
            item["best_val_mrr"],
        )

        print(
            "lr=",
            cfg["lr"],
        )

        set_seed(TRAIN_SEED)

        model = build_model(
            base_model,
            data.num_entities,
            data.num_relations,
            cfg,
            pretrained=None,
        ).to(device)

        actual_params = (
            model.parameter_count()
        )

        if actual_params != expected_params:
            raise RuntimeError(
                f"{control}: parameter mismatch "
                f"{actual_params} != "
                f"{expected_params}"
            )

        training = train_model(
            model,
            data,
            cfg,
            TRAIN_SEED,
        )

        parameter_nonfinite = 0

        for p in model.parameters():
            parameter_nonfinite += int(
                (~torch.isfinite(p))
                .sum()
                .item()
            )

        audit = inspect_scores(
            model,
            data,
            device,
            batch_size=int(
                cfg.get(
                    "eval_batch_size",
                    32,
                )
            ),
        )

        # A continuous KGE scorer should not produce
        # widespread exact top-score ties.
        degenerate = bool(
            parameter_nonfinite > 0
            or
            audit[
                "nonfinite_score_values"
            ] > 0
            or
            audit[
                "nonfinite_target_queries"
            ] > 0
            or
            audit[
                "target_tie_rate"
            ] > 0.01
            or
            audit[
                "zero_spread_rate"
            ] > 0.01
        )

        if not degenerate:
            all_selected_invalid = False

        row = {
            "control":
                control,

            "base_model":
                base_model,

            "parameters":
                actual_params,

            "selected_trial":
                item[
                    "selected_trial"
                ],

            "reported_hpo_val_mrr":
                item[
                    "best_val_mrr"
                ],

            "retrained_best_val_mrr":
                training[
                    "best_val_mrr"
                ],

            "retrained_best_epoch":
                training[
                    "best_epoch"
                ],

            "parameter_nonfinite":
                parameter_nonfinite,

            "score_audit":
                audit,

            "degenerate":
                degenerate,

            "test_scored":
                False,
        }

        summary[
            control
        ] = row

        print(
            f"retrained_val_MRR="
            f"{training['best_val_mrr']:.6f}"
        )

        print(
            f"best_epoch="
            f"{training['best_epoch']}"
        )

        print(
            f"nonfinite_parameters="
            f"{parameter_nonfinite}"
        )

        print(
            f"nonfinite_scores="
            f"{audit['nonfinite_score_values']}"
        )

        print(
            f"nonfinite_targets="
            f"{audit['nonfinite_target_queries']}"
        )

        print(
            f"rank1_rate="
            f"{audit['rank1_rate']:.6f}"
        )

        print(
            f"target_tie_rate="
            f"{audit['target_tie_rate']:.6f}"
        )

        print(
            f"zero_spread_rate="
            f"{audit['zero_spread_rate']:.6f}"
        )

        print(
            f"max_target_tie_count="
            f"{audit['max_target_tie_count']}"
        )

        print(
            f"max_abs_finite_score="
            f"{audit['max_abs_finite_score']:.6g}"
        )

        print(
            "classification=",
            (
                "DEGENERATE"
                if degenerate
                else "VALID"
            ),
        )

        print()

        del model

        torch.cuda.empty_cache()

    output = {
        "benchmark_seed":
            701,

        "training_seed":
            TRAIN_SEED,

        "test_scored":
            False,

        "controls":
            summary,

        "all_selected_invalid":
            all_selected_invalid,
    }

    save_json(
        HPO_ROOT
        / "selected_score_sanity.json",
        output,
    )

    print("=" * 78)
    print("SANITY AUDIT SUMMARY")
    print("=" * 78)

    for control in CONTROLS:

        row = summary[
            control
        ]

        print(
            f"{control:<15s} "
            f"MRR="
            f"{row['retrained_best_val_mrr']:.6f} "
            f"rank1="
            f"{row['score_audit']['rank1_rate']:.4f} "
            f"tie_rate="
            f"{row['score_audit']['target_tie_rate']:.4f} "
            f"zero_spread="
            f"{row['score_audit']['zero_spread_rate']:.4f} "
            f"nonfinite="
            f"{row['score_audit']['nonfinite_score_values']} "
            f"class="
            f"{'DEGENERATE' if row['degenerate'] else 'VALID'}"
        )

    print()

    if all_selected_invalid:
        print(
            "[PASS] All four MRR=1.0 "
            "selections were confirmed "
            "as degenerate."
        )
        print(
            "Use the highest clean HPO "
            "candidate for each control."
        )
    else:
        print(
            "[CHECK] At least one MRR=1.0 "
            "selection was not classified "
            "as degenerate."
        )

    print()

    print(
        "No test metric was computed."
    )


if __name__ == "__main__":
    main()
