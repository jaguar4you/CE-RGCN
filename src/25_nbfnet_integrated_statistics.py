from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]

PAIRS = [
    (bseed, tseed)
    for bseed in BENCHMARK_SEEDS
    for tseed in TRAINING_SEEDS
]


MODELS = [
    "TransE",
    "DistMult",
    "ComplEx",
    "RotatE",
    "R-GCN",
    "CompGCN",
    "ConvE",
    "TuckER",
    "NBFNet",
    "CE-RGCN",
    "CE-RGCN-B",
]


PROPOSED = [
    "CE-RGCN",
    "CE-RGCN-B",
]


BASELINES = [
    "TransE",
    "DistMult",
    "ComplEx",
    "RotatE",
    "R-GCN",
    "CompGCN",
    "ConvE",
    "TuckER",
    "NBFNet",
]


MODEL_ROOT = {
    "TransE":
        "results/final_main",

    "DistMult":
        "results/final_main",

    "ComplEx":
        "results/final_main",

    "RotatE":
        "results/final_main",

    "R-GCN":
        "results/final_main",

    "CompGCN":
        "results/final_main",

    "ConvE":
        "results/final_main",

    "TuckER":
        "results/final_main",

    "CE-RGCN":
        "results/final_main",

    "CE-RGCN-B":
        "results/final_main",

    "NBFNet":
        "results/nbfnet_main_paired",
}


# Previously finalized aggregate MRRs.
# These are used only as a source-selection/preflight check.
EXPECTED_MRR = {
    "TransE":
        0.1920320419,

    "DistMult":
        0.1181122021,

    "ComplEx":
        0.2962026281,

    "RotatE":
        0.3203843850,

    "R-GCN":
        0.2199554394,

    "CompGCN":
        0.1568156508,

    "ConvE":
        0.1818844079,

    "TuckER":
        0.2784838109,

    "CE-RGCN":
        0.3058620242,

    "CE-RGCN-B":
        0.3302478978,

    # Printed aggregate from the completed
    # NBFNet 10-run experiment.
    "NBFNet":
        0.590666,
}


EXPECTED_TOLERANCE = 5.0e-6


FAMILY_ORDER = [
    "symmetric",
    "antisymmetric",
    "inverse",
    "composition",
    "N-to-N",
    "general",
]


def load_json(
    path: Path,
) -> Any:

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def save_json(
    path: Path,
    obj: Any,
) -> None:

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


def old_metrics_path(
    root: Path,
    bseed: int,
    tseed: int,
    model: str,
) -> Path:

    return (
        root
        / f"benchmark_{bseed}"
        / f"train_{tseed}"
        / model
        / "metrics.json"
    )


def nbfnet_result_path(
    root: Path,
    bseed: int,
    tseed: int,
) -> Path:

    return (
        root
        / f"benchmark_{bseed}"
        / f"train_{tseed}"
        / "result.json"
    )


def normalize_old_metrics(
    obj: dict[str, Any],
) -> dict[str, Any]:

    required = [
        "unconstrained",
        "type_constrained",
        "parameters",
        "training",
    ]

    for key in required:

        if key not in obj:

            raise KeyError(
                f"Old-format metrics "
                f"missing key: {key}"
            )

    return {
        "unconstrained":
            obj["unconstrained"],

        "type_constrained":
            obj["type_constrained"],

        "parameters":
            int(
                obj["parameters"]
            ),

        "training":
            obj["training"],
    }


def normalize_nbfnet_metrics(
    obj: dict[str, Any],
) -> dict[str, Any]:

    if (
        obj.get(
            "status"
        )
        != "PASS"
    ):
        raise RuntimeError(
            "NBFNet result is not PASS."
        )

    if (
        "metrics" not in obj
        or
        "training" not in obj
    ):
        raise KeyError(
            "NBFNet result missing "
            "metrics/training."
        )

    return {
        "unconstrained":
            obj["metrics"]
            ["unconstrained"],

        "type_constrained":
            obj["metrics"]
            ["type_constrained"],

        "parameters":
            int(
                obj["training"]
                ["parameters"]
            ),

        "training":
            obj["training"],
    }


def scalar_metric(
    section: dict[str, Any],
    metric: str,
) -> float:

    # NBFNet:
    # section["overall"]["MRR"]
    #
    # Existing models:
    # section["MRR"]

    if "overall" in section:

        return float(
            section[
                "overall"
            ][metric]
        )

    return float(
        section[
            metric
        ]
    )


def per_family(
    section: dict[str, Any],
) -> dict[str, Any]:

    if (
        "per_family"
        not in section
    ):
        raise KeyError(
            "per_family metrics missing."
        )

    return section[
        "per_family"
    ]


def read_all_results(
    project_root: Path,
):

    results = {}

    missing = []

    for model in MODELS:

        root = (
            project_root
            / MODEL_ROOT[
                model
            ]
        )

        model_runs = {}

        for (
            bseed,
            tseed,
        ) in PAIRS:

            if (
                model
                == "NBFNet"
            ):

                path = (
                    nbfnet_result_path(
                        root,
                        bseed,
                        tseed,
                    )
                )

            else:

                path = (
                    old_metrics_path(
                        root,
                        bseed,
                        tseed,
                        model,
                    )
                )

            if not path.exists():

                missing.append(
                    f"{model}: {path}"
                )

                continue

            raw = load_json(
                path
            )

            if (
                model
                == "NBFNet"
            ):

                normalized = (
                    normalize_nbfnet_metrics(
                        raw
                    )
                )

            else:

                normalized = (
                    normalize_old_metrics(
                        raw
                    )
                )

            model_runs[
                (
                    bseed,
                    tseed,
                )
            ] = normalized

        results[
            model
        ] = model_runs

    if missing:

        raise FileNotFoundError(
            "Missing final-result files. "
            "No statistics were computed.\n"
            +
            "\n".join(
                missing
            )
        )

    for model in MODELS:

        if (
            set(
                results[
                    model
                ]
            )
            != set(PAIRS)
        ):

            raise RuntimeError(
                f"{model}: paired-run "
                f"key mismatch."
            )

    return results


def mean_sd(
    values,
):

    return (
        float(
            statistics.mean(
                values
            )
        ),

        float(
            statistics.stdev(
                values
            )
        ),
    )


# ------------------------------------------------------------------
# Exact Wilcoxon signed-rank
# ------------------------------------------------------------------

def average_ranks(
    values: np.ndarray,
):

    order = np.argsort(
        values,
        kind="mergesort",
    )

    ranks = np.empty(
        len(values),
        dtype=float,
    )

    i = 0

    while i < len(values):

        j = i + 1

        while (
            j < len(values)
            and
            values[
                order[j]
            ]
            ==
            values[
                order[i]
            ]
        ):

            j += 1

        # Ranks are 1-based.
        avg_rank = (
            (i + 1)
            + j
        ) / 2.0

        ranks[
            order[
                i:j
            ]
        ] = avg_rank

        i = j

    return ranks


def exact_wilcoxon(
    differences,
    zero_tolerance=1.0e-15,
):

    differences = np.asarray(
        differences,
        dtype=float,
    )

    nonzero = (
        np.abs(
            differences
        )
        >
        zero_tolerance
    )

    differences = (
        differences[
            nonzero
        ]
    )

    n = len(
        differences
    )

    if n == 0:

        return {
            "n_nonzero":
                0,

            "w_plus":
                0.0,

            "w_minus":
                0.0,

            "p_exact":
                1.0,

            "rank_biserial":
                0.0,
        }

    ranks = average_ranks(
        np.abs(
            differences
        )
    )

    w_plus = float(
        ranks[
            differences > 0
        ].sum()
    )

    w_minus = float(
        ranks[
            differences < 0
        ].sum()
    )

    total_rank = float(
        ranks.sum()
    )

    observed_distance = abs(
        w_plus
        -
        total_rank / 2.0
    )

    total_assignments = (
        1 << n
    )

    extreme = 0

    # Exact permutation distribution:
    # n <= 10 here, so at most 1024.
    for mask in range(
        total_assignments
    ):

        permuted_w_plus = 0.0

        for i in range(
            n
        ):

            if (
                mask
                &
                (1 << i)
            ):

                permuted_w_plus += (
                    ranks[i]
                )

        distance = abs(
            permuted_w_plus
            -
            total_rank / 2.0
        )

        if (
            distance
            >=
            observed_distance
            - 1.0e-12
        ):

            extreme += 1

    p_exact = (
        extreme
        /
        total_assignments
    )

    rank_biserial = (
        (
            w_plus
            -
            w_minus
        )
        /
        total_rank
    )

    return {
        "n_nonzero":
            int(n),

        "w_plus":
            w_plus,

        "w_minus":
            w_minus,

        "p_exact":
            float(
                p_exact
            ),

        "rank_biserial":
            float(
                rank_biserial
            ),
    }


# ------------------------------------------------------------------
# Paired bootstrap
# ------------------------------------------------------------------

def bootstrap_ci(
    differences,
    n_bootstrap,
    seed,
):

    differences = np.asarray(
        differences,
        dtype=float,
    )

    rng = (
        np.random
        .default_rng(
            seed
        )
    )

    n = len(
        differences
    )

    boot_means = np.empty(
        n_bootstrap,
        dtype=float,
    )

    chunk_size = 10000

    cursor = 0

    while (
        cursor
        <
        n_bootstrap
    ):

        count = min(
            chunk_size,
            n_bootstrap
            - cursor,
        )

        indices = rng.integers(
            0,
            n,
            size=(
                count,
                n,
            ),
        )

        boot_means[
            cursor:
            cursor + count
        ] = (
            differences[
                indices
            ]
            .mean(
                axis=1
            )
        )

        cursor += count

    lower, upper = (
        np.quantile(
            boot_means,
            [
                0.025,
                0.975,
            ],
        )
    )

    return (
        float(
            lower
        ),

        float(
            upper
        ),
    )


# ------------------------------------------------------------------
# Holm correction
# ------------------------------------------------------------------

def holm_adjust(
    rows,
):

    m = len(
        rows
    )

    order = sorted(
        range(m),

        key=lambda i:
            rows[i][
                "p_raw"
            ],
    )

    running_max = 0.0

    for (
        rank,
        row_index,
    ) in enumerate(
        order
    ):

        factor = (
            m
            -
            rank
        )

        adjusted = min(
            1.0,

            factor
            *
            rows[
                row_index
            ][
                "p_raw"
            ],
        )

        running_max = max(
            running_max,
            adjusted,
        )

        rows[
            row_index
        ][
            "p_holm"
        ] = float(
            running_max
        )

        rows[
            row_index
        ][
            "significant_holm_0.05"
        ] = bool(
            running_max
            <= 0.05
        )


def main():

    parser = (
        argparse.ArgumentParser()
    )

    parser.add_argument(
        "--project-root",
        default=".",
    )

    parser.add_argument(
        "--out",
        default=(
            "results/"
            "nbfnet_integrated_statistics"
        ),
    )

    parser.add_argument(
        "--bootstrap",
        type=int,
        default=100000,
    )

    args = parser.parse_args()

    project_root = (
        Path(
            args.project_root
        )
        .resolve()
    )

    out_root = (
        project_root
        / args.out
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = (
        read_all_results(
            project_root
        )
    )

    print(
        "=" * 78
    )

    print(
        "11-MODEL FINAL RESULT PREFLIGHT"
    )

    print(
        "=" * 78
    )

    # --------------------------------------------------------------
    # Source/path validation using previously finalized MRRs
    # --------------------------------------------------------------

    for model in MODELS:

        values = [
            scalar_metric(
                results[
                    model
                ][pair][
                    "unconstrained"
                ],
                "MRR",
            )

            for pair in PAIRS
        ]

        observed = float(
            statistics.mean(
                values
            )
        )

        expected = (
            EXPECTED_MRR[
                model
            ]
        )

        error = abs(
            observed
            -
            expected
        )

        if (
            error
            >
            EXPECTED_TOLERANCE
        ):

            raise RuntimeError(
                f"{model}: final-result "
                f"source mismatch. "
                f"observed MRR="
                f"{observed:.10f}, "
                f"expected="
                f"{expected:.10f}, "
                f"error="
                f"{error:.3e}"
            )

        print(
            f"[PASS] "
            f"{model:<10s} "
            f"10/10 runs "
            f"MRR={observed:.10f} "
            f"root="
            f"{MODEL_ROOT[model]}",
            flush=True,
        )

    print()

    print(
        "[PASS] All 110 model-run "
        "records validated before "
        "statistics."
    )

    # --------------------------------------------------------------
    # Final 11-model table
    # --------------------------------------------------------------

    aggregate_rows = []

    for model in MODELS:

        runs = results[
            model
        ]

        mrr = [
            scalar_metric(
                runs[p][
                    "unconstrained"
                ],
                "MRR",
            )
            for p in PAIRS
        ]

        h1 = [
            scalar_metric(
                runs[p][
                    "unconstrained"
                ],
                "Hits@1",
            )
            for p in PAIRS
        ]

        h3 = [
            scalar_metric(
                runs[p][
                    "unconstrained"
                ],
                "Hits@3",
            )
            for p in PAIRS
        ]

        h10 = [
            scalar_metric(
                runs[p][
                    "unconstrained"
                ],
                "Hits@10",
            )
            for p in PAIRS
        ]

        type_mrr = [
            scalar_metric(
                runs[p][
                    "type_constrained"
                ],
                "MRR",
            )
            for p in PAIRS
        ]

        params = sorted(
            {
                int(
                    runs[p][
                        "parameters"
                    ]
                )
                for p in PAIRS
            }
        )

        if (
            len(
                params
            )
            != 1
        ):

            raise RuntimeError(
                f"{model}: parameter "
                f"count changed across runs."
            )

        mrr_mean, mrr_sd = (
            mean_sd(
                mrr
            )
        )

        h1_mean, h1_sd = (
            mean_sd(
                h1
            )
        )

        h3_mean, h3_sd = (
            mean_sd(
                h3
            )
        )

        h10_mean, h10_sd = (
            mean_sd(
                h10
            )
        )

        tmrr_mean, tmrr_sd = (
            mean_sd(
                type_mrr
            )
        )

        aggregate_rows.append(
            {
                "model":
                    model,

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

                "parameters":
                    params[0],
            }
        )

    aggregate_rows.sort(
        key=lambda x:
            x[
                "MRR_mean"
            ],
        reverse=True,
    )

    table_path = (
        out_root
        / "final_11_model_table.csv"
    )

    with table_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = (
            csv.DictWriter(
                f,
                fieldnames=list(
                    aggregate_rows[0]
                    .keys()
                ),
            )
        )

        writer.writeheader()

        writer.writerows(
            aggregate_rows
        )

    # --------------------------------------------------------------
    # Family table
    # --------------------------------------------------------------

    family_rows = []

    for model in MODELS:

        runs = results[
            model
        ]

        row = {
            "model":
                model
        }

        for family in (
            FAMILY_ORDER
        ):

            values = []

            for pair in PAIRS:

                families = (
                    per_family(
                        runs[pair][
                            "unconstrained"
                        ]
                    )
                )

                if (
                    family
                    not in families
                ):

                    raise RuntimeError(
                        f"{model}: missing "
                        f"family={family}. "
                        f"available="
                        f"{sorted(families)}"
                    )

                values.append(
                    float(
                        families[
                            family
                        ][
                            "MRR"
                        ]
                    )
                )

            mean, sd = (
                mean_sd(
                    values
                )
            )

            row[
                f"{family}_MRR_mean"
            ] = mean

            row[
                f"{family}_MRR_sd"
            ] = sd

        family_rows.append(
            row
        )

    family_path = (
        out_root
        / "final_11_model_family_table.csv"
    )

    with family_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = (
            csv.DictWriter(
                f,
                fieldnames=list(
                    family_rows[0]
                    .keys()
                ),
            )
        )

        writer.writeheader()

        writer.writerows(
            family_rows
        )

    # --------------------------------------------------------------
    # Raw paired MRR table
    # --------------------------------------------------------------

    paired_rows = []

    for (
        bseed,
        tseed,
    ) in PAIRS:

        row = {
            "benchmark_seed":
                bseed,

            "training_seed":
                tseed,
        }

        for model in MODELS:

            row[
                model
            ] = scalar_metric(
                results[
                    model
                ][
                    (
                        bseed,
                        tseed,
                    )
                ][
                    "unconstrained"
                ],
                "MRR",
            )

        paired_rows.append(
            row
        )

    paired_path = (
        out_root
        / "paired_mrr_11_models.csv"
    )

    with paired_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = (
            csv.DictWriter(
                f,
                fieldnames=list(
                    paired_rows[0]
                    .keys()
                ),
            )
        )

        writer.writeheader()

        writer.writerows(
            paired_rows
        )

    # --------------------------------------------------------------
    # 18 predeclared paired comparisons
    #
    # CE-RGCN / CE-RGCN-B
    # versus nine baselines.
    # --------------------------------------------------------------

    comparison_rows = []

    comparison_index = 0

    for proposed in (
        PROPOSED
    ):

        proposed_values = (
            np.asarray(
                [
                    scalar_metric(
                        results[
                            proposed
                        ][pair][
                            "unconstrained"
                        ],
                        "MRR",
                    )

                    for pair in PAIRS
                ],
                dtype=float,
            )
        )

        for baseline in (
            BASELINES
        ):

            baseline_values = (
                np.asarray(
                    [
                        scalar_metric(
                            results[
                                baseline
                            ][pair][
                                "unconstrained"
                            ],
                            "MRR",
                        )

                        for pair in PAIRS
                    ],
                    dtype=float,
                )
            )

            difference = (
                proposed_values
                -
                baseline_values
            )

            wilcoxon = (
                exact_wilcoxon(
                    difference
                )
            )

            ci_low, ci_high = (
                bootstrap_ci(
                    difference,

                    n_bootstrap=
                        args.bootstrap,

                    seed=
                        20261124
                        +
                        comparison_index,
                )
            )

            comparison_index += 1

            comparison_rows.append(
                {
                    "proposed":
                        proposed,

                    "baseline":
                        baseline,

                    "n_pairs":
                        10,

                    "mean_proposed":
                        float(
                            proposed_values
                            .mean()
                        ),

                    "mean_baseline":
                        float(
                            baseline_values
                            .mean()
                        ),

                    # Positive:
                    # proposed better.
                    # Negative:
                    # baseline better.
                    "mean_difference":
                        float(
                            difference
                            .mean()
                        ),

                    "bootstrap95_low":
                        ci_low,

                    "bootstrap95_high":
                        ci_high,

                    "wins":
                        int(
                            (
                                difference
                                > 0
                            )
                            .sum()
                        ),

                    "ties":
                        int(
                            (
                                difference
                                == 0
                            )
                            .sum()
                        ),

                    "losses":
                        int(
                            (
                                difference
                                < 0
                            )
                            .sum()
                        ),

                    "wilcoxon_n_nonzero":
                        wilcoxon[
                            "n_nonzero"
                        ],

                    "wilcoxon_w_plus":
                        wilcoxon[
                            "w_plus"
                        ],

                    "wilcoxon_w_minus":
                        wilcoxon[
                            "w_minus"
                        ],

                    "rank_biserial":
                        wilcoxon[
                            "rank_biserial"
                        ],

                    "p_raw":
                        wilcoxon[
                            "p_exact"
                        ],
                }
            )

    if (
        len(
            comparison_rows
        )
        != 18
    ):

        raise RuntimeError(
            "Expected exactly "
            "18 main comparisons."
        )

    holm_adjust(
        comparison_rows
    )

    stats_path = (
        out_root
        / "holm18_main_comparisons.csv"
    )

    with stats_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = (
            csv.DictWriter(
                f,
                fieldnames=list(
                    comparison_rows[0]
                    .keys()
                ),
            )
        )

        writer.writeheader()

        writer.writerows(
            comparison_rows
        )

    # --------------------------------------------------------------
    # Protocol manifest
    # --------------------------------------------------------------

    save_json(
        out_root
        / "protocol.json",

        {
            "models":
                MODELS,

            "proposed_models":
                PROPOSED,

            "baselines":
                BASELINES,

            "paired_runs":
                [
                    {
                        "benchmark_seed":
                            bseed,

                        "training_seed":
                            tseed,
                    }

                    for (
                        bseed,
                        tseed,
                    )
                    in PAIRS
                ],

            "statistical_unit":
                (
                    "10 paired model runs "
                    "(5 benchmark seeds x "
                    "2 training seeds)"
                ),

            "main_test_family_size":
                18,

            "test":
                (
                    "two-sided exact paired "
                    "Wilcoxon signed-rank"
                ),

            "effect_size":
                (
                    "matched-pairs "
                    "rank-biserial correlation"
                ),

            "confidence_interval":
                (
                    "paired bootstrap "
                    "percentile 95% CI, "
                    f"{args.bootstrap} "
                    "resamples"
                ),

            "multiplicity":
                (
                    "Holm step-down across "
                    "18 predeclared "
                    "CE-vs-baseline MRR "
                    "comparisons"
                ),

            "difference_direction":
                (
                    "proposed minus baseline"
                ),

            "model_roots":
                MODEL_ROOT,
        },
    )

    # --------------------------------------------------------------
    # Console report
    # --------------------------------------------------------------

    print()

    print(
        "=" * 78
    )

    print(
        "FINAL 11-MODEL MRR RANKING"
    )

    print(
        "=" * 78
    )

    for (
        rank,
        row,
    ) in enumerate(
        aggregate_rows,
        start=1,
    ):

        print(
            f"{rank:2d}. "
            f"{row['model']:<10s} "
            f"MRR="
            f"{row['MRR_mean']:.6f} "
            f"짹 "
            f"{row['MRR_sd']:.6f} "
            f"H@1="
            f"{row['Hits1_mean']:.6f} "
            f"H@3="
            f"{row['Hits3_mean']:.6f} "
            f"H@10="
            f"{row['Hits10_mean']:.6f} "
            f"type-MRR="
            f"{row['type_MRR_mean']:.6f} "
            f"params="
            f"{row['parameters']}"
        )

    print()

    print(
        "=" * 78
    )

    print(
        "HOLM-18 PAIRED MRR COMPARISONS"
    )

    print(
        "difference = proposed - baseline"
    )

    print(
        "=" * 78
    )

    for proposed in (
        PROPOSED
    ):

        print()

        print(
            f"[{proposed}]"
        )

        for row in (
            comparison_rows
        ):

            if (
                row[
                    "proposed"
                ]
                !=
                proposed
            ):
                continue

            print(
                f"vs "
                f"{row['baseline']:<8s} "
                f"diff="
                f"{row['mean_difference']:+.6f} "
                f"CI=["
                f"{row['bootstrap95_low']:+.6f}, "
                f"{row['bootstrap95_high']:+.6f}] "
                f"W/L/T="
                f"{row['wins']}/"
                f"{row['losses']}/"
                f"{row['ties']} "
                f"RB="
                f"{row['rank_biserial']:+.4f} "
                f"p="
                f"{row['p_raw']:.9f} "
                f"Holm="
                f"{row['p_holm']:.9f} "
                f"sig="
                f"{row['significant_holm_0.05']}"
            )

    print()

    print(
        "Outputs:"
    )

    for filename in [
        "final_11_model_table.csv",
        "final_11_model_family_table.csv",
        "paired_mrr_11_models.csv",
        "holm18_main_comparisons.csv",
        "protocol.json",
    ]:

        print(
            "  ",
            out_root
            / filename,
        )

    print()

    print(
        "[PASS] INTEGRATED "
        "11-MODEL STATISTICS COMPLETED"
    )


if __name__ == "__main__":
    main()
