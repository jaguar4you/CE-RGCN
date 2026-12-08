from __future__ import annotations

import csv
import itertools
import json
import math
import random
import statistics
from pathlib import Path


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]

PAIRS = [
    ("R-GCN-PM-B", "CE-RGCN-B"),
    ("CompGCN-PM-B", "CE-RGCN-B"),
    ("R-GCN-PM-F", "CE-RGCN"),
    ("CompGCN-PM-F", "CE-RGCN"),
]

EXPECTED_PARAMS = {
    "R-GCN-PM-B": 1_678_560,
    "CompGCN-PM-B": 1_680_510,
    "R-GCN-PM-F": 6_658_560,
    "CompGCN-PM-F": 6_657_662,

    "CE-RGCN-B": 1_678_560,
    "CE-RGCN": 6_658_560,

    "R-GCN": 774_756,
    "CompGCN": 350_336,
}

STANDARD_FOR_PM = {
    "R-GCN-PM-B": "R-GCN",
    "CompGCN-PM-B": "CompGCN",
    "R-GCN-PM-F": "R-GCN",
    "CompGCN-PM-F": "CompGCN",
}

CAPACITY_ROOT = Path(
    "results/capacity_matched_controls/main"
)

OUTPUT_ROOT = Path(
    "results/capacity_matched_controls/statistics"
)

MAIN_ROOT_CANDIDATES = [
    Path("results/main_converged"),
    Path("results/main"),
]


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path: Path, obj):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            obj,
            indent=2,
        ),
        encoding="utf-8",
    )


def write_csv(path: Path, rows, fieldnames=None):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = list(rows)

    if not rows:
        raise RuntimeError(
            f"No rows for {path}"
        )

    if fieldnames is None:
        fieldnames = list(
            rows[0].keys()
        )

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def get_params(metrics):
    if "parameters" not in metrics:
        raise KeyError(
            "metrics.json has no "
            "'parameters' field"
        )

    return int(
        metrics["parameters"]
    )


def get_model_metric(
    metrics,
    protocol,
    metric,
):
    return float(
        metrics[
            protocol
        ][
            metric
        ]
    )


def load_capacity_control(
    control,
    bseed,
    tseed,
):
    path = (
        CAPACITY_ROOT
        / f"benchmark_{bseed}"
        / f"train_{tseed}"
        / control
        / "metrics.json"
    )

    obj = load_json(path)

    if obj.get("status") != "PASS":
        raise RuntimeError(
            f"{control} "
            f"b={bseed} t={tseed} "
            "is not PASS"
        )

    actual = get_params(obj)
    expected = EXPECTED_PARAMS[control]

    if actual != expected:
        raise RuntimeError(
            f"{control}: parameters "
            f"{actual} != {expected}"
        )

    return obj, path


def find_main_model(
    model,
    bseed,
    tseed,
):
    expected = EXPECTED_PARAMS[
        model
    ]

    found = []

    for root in MAIN_ROOT_CANDIDATES:

        path = (
            root
            / f"benchmark_{bseed}"
            / f"train_{tseed}"
            / model
            / "metrics.json"
        )

        if not path.exists():
            continue

        try:
            obj = load_json(path)
            actual = get_params(obj)

        except Exception:
            continue

        if actual == expected:
            found.append(
                (obj, path)
            )

    if not found:
        raise FileNotFoundError(
            f"Could not find validated "
            f"{model} metrics for "
            f"b={bseed}, t={tseed}"
        )

    # Prefer main_converged if both exist.
    return found[0]


def mean_sd(values):
    return (
        statistics.mean(values),
        statistics.stdev(values),
    )


def average_ranks(values):
    """
    Average ranks for absolute paired
    differences, rank 1 = smallest.
    """

    indexed = sorted(
        enumerate(values),
        key=lambda x: x[1],
    )

    ranks = [
        0.0
    ] * len(values)

    i = 0

    while i < len(indexed):

        j = i + 1

        while (
            j < len(indexed)
            and
            indexed[j][1]
            == indexed[i][1]
        ):
            j += 1

        # ranks i+1 ... j
        avg_rank = (
            (i + 1 + j)
            / 2.0
        )

        for k in range(i, j):
            original_index = (
                indexed[k][0]
            )

            ranks[
                original_index
            ] = avg_rank

        i = j

    return ranks


def exact_wilcoxon_signed_rank(
    differences,
    zero_tol=1e-15,
):
    """
    Exact two-sided signed-rank test
    by enumerating all sign assignments.

    Positive difference means:
        target CE model > capacity control.
    """

    nonzero = [
        float(x)
        for x in differences
        if abs(float(x)) > zero_tol
    ]

    n = len(nonzero)

    if n == 0:
        return {
            "n_nonzero": 0,
            "W_plus": 0.0,
            "W_minus": 0.0,
            "W_min": 0.0,
            "p_exact_two_sided": 1.0,
            "rank_biserial": 0.0,
        }

    abs_values = [
        abs(x)
        for x in nonzero
    ]

    ranks = average_ranks(
        abs_values
    )

    w_plus = sum(
        r
        for d, r in zip(
            nonzero,
            ranks,
        )
        if d > 0
    )

    w_minus = sum(
        r
        for d, r in zip(
            nonzero,
            ranks,
        )
        if d < 0
    )

    total_rank = sum(ranks)

    # Exact permutation distribution.
    all_w_plus = []

    for signs in itertools.product(
        (-1, 1),
        repeat=n,
    ):

        wp = sum(
            rank
            for sign, rank in zip(
                signs,
                ranks,
            )
            if sign > 0
        )

        all_w_plus.append(
            wp
        )

    total = len(
        all_w_plus
    )

    eps = 1e-12

    lower = sum(
        1
        for x in all_w_plus
        if x <= w_plus + eps
    ) / total

    upper = sum(
        1
        for x in all_w_plus
        if x >= w_plus - eps
    ) / total

    p_two = min(
        1.0,
        2.0 * min(
            lower,
            upper,
        ),
    )

    rb = (
        (w_plus - w_minus)
        / total_rank
    )

    return {
        "n_nonzero":
            n,

        "W_plus":
            w_plus,

        "W_minus":
            w_minus,

        "W_min":
            min(
                w_plus,
                w_minus,
            ),

        "p_exact_two_sided":
            p_two,

        "rank_biserial":
            rb,
    }


def bootstrap_mean_ci(
    differences,
    iterations=100_000,
    seed=20261202,
):
    """
    Paired bootstrap percentile CI
    for mean paired difference.
    """

    values = [
        float(x)
        for x in differences
    ]

    n = len(values)

    rng = random.Random(
        seed
    )

    boot = []

    for _ in range(
        iterations
    ):

        sample = [
            values[
                rng.randrange(n)
            ]
            for _ in range(n)
        ]

        boot.append(
            sum(sample) / n
        )

    boot.sort()

    lo_index = int(
        0.025
        * (iterations - 1)
    )

    hi_index = int(
        0.975
        * (iterations - 1)
    )

    return (
        boot[lo_index],
        boot[hi_index],
    )


def holm_adjust(
    rows,
    p_key="p_exact",
):
    """
    Holm step-down adjustment.
    """

    indexed = sorted(
        enumerate(rows),
        key=lambda x:
            x[1][p_key],
    )

    m = len(rows)

    adjusted_raw = [
        0.0
    ] * m

    running_max = 0.0

    for rank, (
        original_index,
        row,
    ) in enumerate(
        indexed,
        start=1,
    ):

        factor = (
            m - rank + 1
        )

        candidate = min(
            1.0,
            factor
            * row[p_key],
        )

        running_max = max(
            running_max,
            candidate,
        )

        adjusted_raw[
            original_index
        ] = running_max

    for i, row in enumerate(rows):

        row[
            "holm4_p"
        ] = adjusted_raw[i]

        row[
            "holm4_significant_0.05"
        ] = (
            adjusted_raw[i]
            < 0.05
        )

    return rows


def main():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=" * 88
    )

    print(
        "CAPACITY-MATCHED CONTROL "
        "FINAL STATISTICAL ANALYSIS"
    )

    print(
        "=" * 88
    )

    print(
        "No model training will be performed."
    )

    print(
        "Paired replicates: "
        "5 benchmark seeds x "
        "2 training seeds = 10"
    )

    print(
        "Inferential comparisons: 4"
    )

    print()

    # ------------------------------------------------------------
    # Phase 1: load all required metrics.
    # ------------------------------------------------------------

    capacity_data = {}
    main_data = {}

    needed_main_models = [
        "CE-RGCN",
        "CE-RGCN-B",
        "R-GCN",
        "CompGCN",
    ]

    source_manifest = []

    for bseed in BENCHMARK_SEEDS:

        for tseed in TRAINING_SEEDS:

            key = (
                bseed,
                tseed,
            )

            for control, _ in PAIRS:

                obj, path = (
                    load_capacity_control(
                        control,
                        bseed,
                        tseed,
                    )
                )

                capacity_data[
                    (
                        control,
                        key,
                    )
                ] = obj

                source_manifest.append(
                    {
                        "model":
                            control,

                        "benchmark_seed":
                            bseed,

                        "training_seed":
                            tseed,

                        "parameters":
                            get_params(obj),

                        "path":
                            str(path),
                    }
                )

            for model in needed_main_models:

                obj, path = (
                    find_main_model(
                        model,
                        bseed,
                        tseed,
                    )
                )

                main_data[
                    (
                        model,
                        key,
                    )
                ] = obj

                source_manifest.append(
                    {
                        "model":
                            model,

                        "benchmark_seed":
                            bseed,

                        "training_seed":
                            tseed,

                        "parameters":
                            get_params(obj),

                        "path":
                            str(path),
                    }
                )

    print(
        "[PASS] All paired artifacts loaded "
        "and parameter counts verified."
    )

    write_csv(
        OUTPUT_ROOT
        / "source_manifest.csv",

        source_manifest,
    )

    # ------------------------------------------------------------
    # Phase 2: aggregate capacity controls.
    # ------------------------------------------------------------

    aggregate_rows = []

    for control, _ in PAIRS:

        values = {
            "MRR": [],
            "Hits@1": [],
            "Hits@3": [],
            "Hits@10": [],
            "type_MRR": [],
        }

        for bseed in BENCHMARK_SEEDS:

            for tseed in TRAINING_SEEDS:

                obj = capacity_data[
                    (
                        control,
                        (
                            bseed,
                            tseed,
                        ),
                    )
                ]

                values[
                    "MRR"
                ].append(
                    get_model_metric(
                        obj,
                        "unconstrained",
                        "MRR",
                    )
                )

                values[
                    "Hits@1"
                ].append(
                    get_model_metric(
                        obj,
                        "unconstrained",
                        "Hits@1",
                    )
                )

                values[
                    "Hits@3"
                ].append(
                    get_model_metric(
                        obj,
                        "unconstrained",
                        "Hits@3",
                    )
                )

                values[
                    "Hits@10"
                ].append(
                    get_model_metric(
                        obj,
                        "unconstrained",
                        "Hits@10",
                    )
                )

                values[
                    "type_MRR"
                ].append(
                    get_model_metric(
                        obj,
                        "type_constrained",
                        "MRR",
                    )
                )

        mrr_mean, mrr_sd = mean_sd(
            values["MRR"]
        )

        h1_mean, h1_sd = mean_sd(
            values["Hits@1"]
        )

        h3_mean, h3_sd = mean_sd(
            values["Hits@3"]
        )

        h10_mean, h10_sd = mean_sd(
            values["Hits@10"]
        )

        tmrr_mean, tmrr_sd = mean_sd(
            values["type_MRR"]
        )

        aggregate_rows.append(
            {
                "model":
                    control,

                "parameters":
                    EXPECTED_PARAMS[
                        control
                    ],

                "runs":
                    10,

                "MRR_mean":
                    mrr_mean,

                "MRR_sd":
                    mrr_sd,

                "Hits1_mean":
                    h1_mean,

                "Hits1_sd":
                    h1_sd,

                "Hits3_mean":
                    h3_mean,

                "Hits3_sd":
                    h3_sd,

                "Hits10_mean":
                    h10_mean,

                "Hits10_sd":
                    h10_sd,

                "type_MRR_mean":
                    tmrr_mean,

                "type_MRR_sd":
                    tmrr_sd,
            }
        )

    write_csv(
        OUTPUT_ROOT
        / "capacity_control_aggregate.csv",

        aggregate_rows,
    )

    # ------------------------------------------------------------
    # Phase 3: inferential parameter-matched comparisons.
    #
    # Difference = CE target - capacity-matched control.
    # Positive => CE better.
    # Negative => capacity control better.
    # ------------------------------------------------------------

    comparison_rows = []
    paired_rows = []

    for comparison_index, (
        control,
        target,
    ) in enumerate(
        PAIRS,
        start=1,
    ):

        control_values = []
        target_values = []

        differences = []

        wins_target = 0
        wins_control = 0
        ties = 0

        for bseed in BENCHMARK_SEEDS:

            for tseed in TRAINING_SEEDS:

                key = (
                    bseed,
                    tseed,
                )

                control_obj = (
                    capacity_data[
                        (
                            control,
                            key,
                        )
                    ]
                )

                target_obj = (
                    main_data[
                        (
                            target,
                            key,
                        )
                    ]
                )

                control_mrr = (
                    get_model_metric(
                        control_obj,
                        "unconstrained",
                        "MRR",
                    )
                )

                target_mrr = (
                    get_model_metric(
                        target_obj,
                        "unconstrained",
                        "MRR",
                    )
                )

                diff = (
                    target_mrr
                    - control_mrr
                )

                control_values.append(
                    control_mrr
                )

                target_values.append(
                    target_mrr
                )

                differences.append(
                    diff
                )

                if diff > 1e-15:
                    wins_target += 1

                elif diff < -1e-15:
                    wins_control += 1

                else:
                    ties += 1

                paired_rows.append(
                    {
                        "comparison":
                            (
                                f"{target} - "
                                f"{control}"
                            ),

                        "benchmark_seed":
                            bseed,

                        "training_seed":
                            tseed,

                        "target":
                            target,

                        "control":
                            control,

                        "target_MRR":
                            target_mrr,

                        "control_MRR":
                            control_mrr,

                        "paired_difference":
                            diff,
                    }
                )

        control_mean, control_sd = (
            mean_sd(
                control_values
            )
        )

        target_mean, target_sd = (
            mean_sd(
                target_values
            )
        )

        diff_mean, diff_sd = (
            mean_sd(
                differences
            )
        )

        ci_lo, ci_hi = (
            bootstrap_mean_ci(
                differences,
                iterations=100_000,
                seed=(
                    20261202
                    + comparison_index
                ),
            )
        )

        wilcox = (
            exact_wilcoxon_signed_rank(
                differences
            )
        )

        comparison_rows.append(
            {
                "comparison":
                    (
                        f"{target} - "
                        f"{control}"
                    ),

                "target":
                    target,

                "control":
                    control,

                "target_parameters":
                    EXPECTED_PARAMS[
                        target
                    ],

                "control_parameters":
                    EXPECTED_PARAMS[
                        control
                    ],

                "parameter_gap":
                    (
                        EXPECTED_PARAMS[
                            control
                        ]
                        -
                        EXPECTED_PARAMS[
                            target
                        ]
                    ),

                "parameter_gap_pct":
                    (
                        (
                            EXPECTED_PARAMS[
                                control
                            ]
                            -
                            EXPECTED_PARAMS[
                                target
                            ]
                        )
                        /
                        EXPECTED_PARAMS[
                            target
                        ]
                        * 100.0
                    ),

                "n_pairs":
                    10,

                "target_MRR_mean":
                    target_mean,

                "target_MRR_sd":
                    target_sd,

                "control_MRR_mean":
                    control_mean,

                "control_MRR_sd":
                    control_sd,

                "mean_difference_target_minus_control":
                    diff_mean,

                "sd_difference":
                    diff_sd,

                "bootstrap95_low":
                    ci_lo,

                "bootstrap95_high":
                    ci_hi,

                "target_wins":
                    wins_target,

                "control_wins":
                    wins_control,

                "ties":
                    ties,

                "wilcoxon_n_nonzero":
                    wilcox[
                        "n_nonzero"
                    ],

                "W_plus":
                    wilcox[
                        "W_plus"
                    ],

                "W_minus":
                    wilcox[
                        "W_minus"
                    ],

                "W_min":
                    wilcox[
                        "W_min"
                    ],

                "p_exact":
                    wilcox[
                        "p_exact_two_sided"
                    ],

                "rank_biserial":
                    wilcox[
                        "rank_biserial"
                    ],
            }
        )

    comparison_rows = holm_adjust(
        comparison_rows,
        p_key="p_exact",
    )

    write_csv(
        OUTPUT_ROOT
        / "capacity_control_paired_runs.csv",

        paired_rows,
    )

    write_csv(
        OUTPUT_ROOT
        / "capacity_control_paired_comparisons.csv",

        comparison_rows,
    )

    # ------------------------------------------------------------
    # Phase 4: descriptive standard baseline vs capacity control.
    #
    # No additional formal hypothesis family is introduced here.
    # ------------------------------------------------------------

    descriptive_rows = []

    for control, _ in PAIRS:

        standard = (
            STANDARD_FOR_PM[
                control
            ]
        )

        pm_values = []
        standard_values = []
        differences = []

        for bseed in BENCHMARK_SEEDS:

            for tseed in TRAINING_SEEDS:

                key = (
                    bseed,
                    tseed,
                )

                pm_obj = capacity_data[
                    (
                        control,
                        key,
                    )
                ]

                std_obj = main_data[
                    (
                        standard,
                        key,
                    )
                ]

                pm_mrr = (
                    get_model_metric(
                        pm_obj,
                        "unconstrained",
                        "MRR",
                    )
                )

                std_mrr = (
                    get_model_metric(
                        std_obj,
                        "unconstrained",
                        "MRR",
                    )
                )

                pm_values.append(
                    pm_mrr
                )

                standard_values.append(
                    std_mrr
                )

                differences.append(
                    pm_mrr
                    - std_mrr
                )

        pm_mean, pm_sd = (
            mean_sd(
                pm_values
            )
        )

        std_mean, std_sd = (
            mean_sd(
                standard_values
            )
        )

        diff_mean, diff_sd = (
            mean_sd(
                differences
            )
        )

        descriptive_rows.append(
            {
                "standard_model":
                    standard,

                "capacity_control":
                    control,

                "standard_parameters":
                    EXPECTED_PARAMS[
                        standard
                    ],

                "capacity_parameters":
                    EXPECTED_PARAMS[
                        control
                    ],

                "parameter_multiplier":
                    (
                        EXPECTED_PARAMS[
                            control
                        ]
                        /
                        EXPECTED_PARAMS[
                            standard
                        ]
                    ),

                "standard_MRR_mean":
                    std_mean,

                "standard_MRR_sd":
                    std_sd,

                "capacity_MRR_mean":
                    pm_mean,

                "capacity_MRR_sd":
                    pm_sd,

                "mean_change_PM_minus_standard":
                    diff_mean,

                "sd_paired_change":
                    diff_sd,
            }
        )

    write_csv(
        OUTPUT_ROOT
        / "standard_vs_capacity_descriptive.csv",

        descriptive_rows,
    )

    # ------------------------------------------------------------
    # Phase 5: machine-readable summary.
    # ------------------------------------------------------------

    final = {
        "protocol": {
            "benchmark_seeds":
                BENCHMARK_SEEDS,

            "training_seeds":
                TRAINING_SEEDS,

            "paired_runs":
                10,

            "inferential_comparisons":
                4,

            "difference_direction":
                (
                    "target CE model minus "
                    "capacity-matched control"
                ),

            "wilcoxon":
                (
                    "exact two-sided signed-rank "
                    "via exhaustive sign enumeration"
                ),

            "bootstrap":
                {
                    "type":
                        (
                            "paired percentile "
                            "bootstrap of mean difference"
                        ),

                    "iterations":
                        100_000,

                    "confidence":
                        0.95,
                },

            "multiplicity":
                "Holm correction across 4 comparisons",
        },

        "aggregate":
            aggregate_rows,

        "comparisons":
            comparison_rows,

        "standard_vs_capacity_descriptive":
            descriptive_rows,
    }

    save_json(
        OUTPUT_ROOT
        / "capacity_control_statistics.json",

        final,
    )

    # ------------------------------------------------------------
    # Console report.
    # ------------------------------------------------------------

    print()

    print(
        "=" * 88
    )

    print(
        "CAPACITY CONTROL AGGREGATE"
    )

    print(
        "=" * 88
    )

    for row in aggregate_rows:

        print(
            f"{row['model']:<15s} "
            f"params="
            f"{row['parameters']:,} "
            f"MRR="
            f"{row['MRR_mean']:.6f}"
            f"±"
            f"{row['MRR_sd']:.6f} "
            f"H1="
            f"{row['Hits1_mean']:.6f} "
            f"H3="
            f"{row['Hits3_mean']:.6f} "
            f"H10="
            f"{row['Hits10_mean']:.6f} "
            f"type_MRR="
            f"{row['type_MRR_mean']:.6f}"
        )

    print()

    print(
        "=" * 88
    )

    print(
        "PARAMETER-MATCHED PAIRED COMPARISONS"
    )

    print(
        "=" * 88
    )

    print(
        "Difference = target CE model "
        "- capacity-matched control"
    )

    print()

    for row in comparison_rows:

        print(
            f"{row['comparison']}"
        )

        print(
            f"  target="
            f"{row['target_MRR_mean']:.6f}"
            f"±"
            f"{row['target_MRR_sd']:.6f}"
        )

        print(
            f"  control="
            f"{row['control_MRR_mean']:.6f}"
            f"±"
            f"{row['control_MRR_sd']:.6f}"
        )

        print(
            f"  diff="
            f"{row['mean_difference_target_minus_control']:+.6f} "
            f"95%CI["
            f"{row['bootstrap95_low']:+.6f}, "
            f"{row['bootstrap95_high']:+.6f}]"
        )

        print(
            f"  W/L/T="
            f"{row['target_wins']}/"
            f"{row['control_wins']}/"
            f"{row['ties']} "
            f"RB="
            f"{row['rank_biserial']:+.4f} "
            f"p_exact="
            f"{row['p_exact']:.8f} "
            f"Holm4="
            f"{row['holm4_p']:.8f} "
            f"sig="
            f"{row['holm4_significant_0.05']}"
        )

    print()

    print(
        "=" * 88
    )

    print(
        "STANDARD BASELINE -> "
        "PARAMETER-MATCHED CONTROL "
        "(DESCRIPTIVE)"
    )

    print(
        "=" * 88
    )

    for row in descriptive_rows:

        print(
            f"{row['standard_model']} -> "
            f"{row['capacity_control']}: "
            f"params x"
            f"{row['parameter_multiplier']:.2f}, "
            f"MRR "
            f"{row['standard_MRR_mean']:.6f} "
            f"-> "
            f"{row['capacity_MRR_mean']:.6f}, "
            f"change="
            f"{row['mean_change_PM_minus_standard']:+.6f}"
        )

    print()

    print(
        "[PASS] FINAL CAPACITY-CONTROL "
        "STATISTICAL ANALYSIS COMPLETED"
    )

    print()

    print(
        "Outputs:"
    )

    print(
        "  "
        + str(
            OUTPUT_ROOT
            / "capacity_control_aggregate.csv"
        )
    )

    print(
        "  "
        + str(
            OUTPUT_ROOT
            / "capacity_control_paired_comparisons.csv"
        )
    )

    print(
        "  "
        + str(
            OUTPUT_ROOT
            / "standard_vs_capacity_descriptive.csv"
        )
    )

    print(
        "  "
        + str(
            OUTPUT_ROOT
            / "capacity_control_statistics.json"
        )
    )


if __name__ == "__main__":
    main()