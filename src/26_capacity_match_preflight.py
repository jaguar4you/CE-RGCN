from __future__ import annotations

import copy
import json
import sys
from pathlib import Path


DATA_DIR = Path("data/seed_101")

RGCN_CFG_PATH = Path(
    "results/main/benchmark_101/train_17/R-GCN/config.json"
)

COMPGCN_CFG_PATH = Path(
    "results/main_converged/benchmark_101/train_17/CompGCN/config.json"
)

CE_CFG_PATH = Path(
    "results/main_converged/benchmark_101/train_17/CE-RGCN/config.json"
)

CEB_CFG_PATH = Path(
    "results/main_converged/benchmark_101/train_17/CE-RGCN-B/config.json"
)

OUT_DIR = Path("results/capacity_matched_controls")


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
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


def ce_full_formula(
    n,
    m,
    d,
    layers,
):
    """
    Corrected Proposition 4:

    2d(n+m)
      + L(m' + 1)(2d)^2,

    where m' = 2m.

    +1 is the self-loop matrix.
    """

    m_prime = 2 * m
    width = 2 * d

    return (
        width * (n + m)
        +
        layers
        * (m_prime + 1)
        * width
        * width
    )


def ce_basis_formula(
    n,
    m,
    d,
    layers,
    bases,
):
    """
    Corrected Proposition 4:

    2d(n+m)
      + L[
          B(2d)^2
          + m'B
          + (2d)^2
        ]

    = 2d(n+m)
      + L[
          (B+1)(2d)^2
          + m'B
        ].
    """

    m_prime = 2 * m
    width = 2 * d

    return (
        width * (n + m)
        +
        layers
        * (
            (bases + 1)
            * width
            * width
            +
            m_prime
            * bases
        )
    )


def find_compgcn_dim(
    n,
    m,
    layers,
    target,
):
    """
    Current CompGCN implementation:

      entity embedding       = n*d
      forward/inverse rel.   = 2m*d
      each layer             = 3*d^2
                               msg_w
                               self_w
                               rel_w

    P = (n + 2m)d + 3L d^2.
    """

    best = None

    for d in range(
        1,
        2049,
    ):

        params = (
            (n + 2 * m) * d
            +
            3
            * layers
            * d
            * d
        )

        error = abs(
            params
            - target
        )

        candidate = (
            error,
            d,
            params,
        )

        if (
            best is None
            or candidate < best
        ):
            best = candidate

    return (
        best[1],
        best[2],
    )


def main():

    root = Path.cwd().resolve()

    sys.path.insert(
        0,
        str(
            root / "src"
        ),
    )

    from kgdata import load_kg
    from models import build_model

    data = load_kg(
        DATA_DIR
    )

    n = data.num_entities
    m = data.num_relations

    if n != 1923:
        raise RuntimeError(
            f"Unexpected entity count: {n}"
        )

    if m != 23:
        raise RuntimeError(
            f"Unexpected relation count: {m}"
        )

    if len(data.train) != 10059:
        raise RuntimeError(
            f"Unexpected train count: "
            f"{len(data.train)}"
        )

    rgcn_cfg = load_json(
        RGCN_CFG_PATH
    )

    comp_cfg = load_json(
        COMPGCN_CFG_PATH
    )

    ce_cfg = load_json(
        CE_CFG_PATH
    )

    ceb_cfg = load_json(
        CEB_CFG_PATH
    )

    ce_d = int(
        ce_cfg["dim"]
    )

    ce_layers = int(
        ce_cfg.get(
            "layers",
            2,
        )
    )

    ceb_d = int(
        ceb_cfg["dim"]
    )

    ceb_layers = int(
        ceb_cfg.get(
            "layers",
            2,
        )
    )

    ceb_bases = int(
        ceb_cfg["bases"]
    )

    if ce_d != ceb_d:
        raise RuntimeError(
            "CE-RGCN and CE-RGCN-B "
            "embedding dimensions differ."
        )

    if ce_layers != ceb_layers:
        raise RuntimeError(
            "CE-RGCN and CE-RGCN-B "
            "layer counts differ."
        )

    if (
        int(
            rgcn_cfg.get(
                "layers",
                2,
            )
        )
        != ce_layers
    ):
        raise RuntimeError(
            "Final R-GCN layer count "
            "does not match CE layer count."
        )

    if (
        int(
            comp_cfg.get(
                "layers",
                2,
            )
        )
        != ce_layers
    ):
        raise RuntimeError(
            "Final CompGCN layer count "
            "does not match CE layer count."
        )

    # ---------------------------------------------------------
    # Verify corrected Proposition 4 against actual models.
    # ---------------------------------------------------------

    ce_model = build_model(
        "CE-RGCN",
        n,
        m,
        ce_cfg,
        pretrained=None,
    )

    ceb_model = build_model(
        "CE-RGCN-B",
        n,
        m,
        ceb_cfg,
        pretrained=None,
    )

    ce_actual = (
        ce_model.parameter_count()
    )

    ceb_actual = (
        ceb_model.parameter_count()
    )

    ce_formula = (
        ce_full_formula(
            n,
            m,
            ce_d,
            ce_layers,
        )
    )

    ceb_formula = (
        ce_basis_formula(
            n,
            m,
            ceb_d,
            ceb_layers,
            ceb_bases,
        )
    )

    if ce_actual != ce_formula:
        raise RuntimeError(
            "CE-RGCN corrected formula "
            f"mismatch: actual={ce_actual}, "
            f"formula={ce_formula}"
        )

    if ceb_actual != ceb_formula:
        raise RuntimeError(
            "CE-RGCN-B corrected formula "
            f"mismatch: actual={ceb_actual}, "
            f"formula={ceb_formula}"
        )

    real_width = (
        2 * ce_d
    )

    # ---------------------------------------------------------
    # Capacity level B:
    # match CE-RGCN-B.
    # ---------------------------------------------------------

    rgcn_b_cfg = copy.deepcopy(
        rgcn_cfg
    )

    rgcn_b_cfg["dim"] = (
        real_width
    )

    rgcn_b_cfg["layers"] = (
        ce_layers
    )

    rgcn_b_cfg["bases"] = (
        ceb_bases
    )

    comp_b_dim, _ = (
        find_compgcn_dim(
            n,
            m,
            ce_layers,
            ceb_actual,
        )
    )

    comp_b_cfg = copy.deepcopy(
        comp_cfg
    )

    comp_b_cfg["dim"] = (
        comp_b_dim
    )

    comp_b_cfg["layers"] = (
        ce_layers
    )

    # ---------------------------------------------------------
    # Capacity level F:
    # match full CE-RGCN.
    #
    # bases=None makes R-GCN use full relation-specific
    # transformation matrices.
    # ---------------------------------------------------------

    rgcn_f_cfg = copy.deepcopy(
        rgcn_cfg
    )

    rgcn_f_cfg["dim"] = (
        real_width
    )

    rgcn_f_cfg["layers"] = (
        ce_layers
    )

    rgcn_f_cfg["bases"] = None

    comp_f_dim, _ = (
        find_compgcn_dim(
            n,
            m,
            ce_layers,
            ce_actual,
        )
    )

    comp_f_cfg = copy.deepcopy(
        comp_cfg
    )

    comp_f_cfg["dim"] = (
        comp_f_dim
    )

    comp_f_cfg["layers"] = (
        ce_layers
    )

    controls = {
        "R-GCN-PM-B": {
            "base_model":
                "R-GCN",

            "target":
                "CE-RGCN-B",

            "config":
                rgcn_b_cfg,
        },

        "CompGCN-PM-B": {
            "base_model":
                "CompGCN",

            "target":
                "CE-RGCN-B",

            "config":
                comp_b_cfg,
        },

        "R-GCN-PM-F": {
            "base_model":
                "R-GCN",

            "target":
                "CE-RGCN",

            "config":
                rgcn_f_cfg,
        },

        "CompGCN-PM-F": {
            "base_model":
                "CompGCN",

            "target":
                "CE-RGCN",

            "config":
                comp_f_cfg,
        },
    }

    targets = {
        "CE-RGCN":
            ce_actual,

        "CE-RGCN-B":
            ceb_actual,
    }

    for (
        control_name,
        item,
    ) in controls.items():

        model = build_model(
            item["base_model"],
            n,
            m,
            item["config"],
            pretrained=None,
        )

        actual = (
            model.parameter_count()
        )

        target = targets[
            item["target"]
        ]

        gap_percent = (
            100.0
            * (
                actual
                - target
            )
            / target
        )

        item[
            "parameter_count"
        ] = actual

        item[
            "target_parameter_count"
        ] = target

        item[
            "parameter_gap_percent"
        ] = gap_percent

        if (
            item[
                "base_model"
            ]
            == "R-GCN"
        ):

            if actual != target:
                raise RuntimeError(
                    f"{control_name}: "
                    "R-GCN is not exactly "
                    "parameter matched."
                )

        else:

            if abs(
                gap_percent
            ) > 0.25:

                raise RuntimeError(
                    f"{control_name}: "
                    "CompGCN mismatch exceeds "
                    f"0.25%: {gap_percent}"
                )

    plan = {
        "purpose":
            (
                "Reviewer 1 M3 "
                "capacity-matched controls"
            ),

        "included_in_main_11_model_table":
            False,

        "included_in_main_holm18_family":
            False,

        "benchmark_seeds":
            [
                101,
                211,
                307,
                401,
                503,
            ],

        "training_seeds":
            [
                17,
                43,
            ],

        "runs_per_control":
            10,

        "optimization_policy":
            (
                "inherit the finalized "
                "baseline training configuration "
                "and modify only "
                "capacity-defining parameters"
            ),

        "dataset": {
            "entities":
                n,

            "relations":
                m,

            "train":
                len(
                    data.train
                ),
        },

        "corrected_parameter_formula": {
            "CE-RGCN":
                (
                    "2d(n+m) + "
                    "L(m_prime+1)(2d)^2"
                ),

            "CE-RGCN-B":
                (
                    "2d(n+m) + "
                    "L[(B+1)(2d)^2 + "
                    "m_prime*B]"
                ),
        },

        "targets": {
            "CE-RGCN":
                ce_actual,

            "CE-RGCN-B":
                ceb_actual,
        },

        "controls":
            controls,
    }

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_json(
        OUT_DIR
        / "capacity_control_plan.json",

        plan,
    )

    print(
        "=" * 78
    )

    print(
        "CAPACITY-MATCHED "
        "CONTROL PREFLIGHT"
    )

    print(
        "=" * 78
    )

    print(
        f"BKG: n={n}, "
        f"m={m}, "
        f"train={len(data.train)}"
    )

    print()

    print(
        "CE-RGCN   "
        f"dim={ce_d} "
        f"width={2*ce_d} "
        f"layers={ce_layers} "
        f"params={ce_actual:,}"
    )

    print(
        "CE-RGCN-B "
        f"dim={ceb_d} "
        f"width={2*ceb_d} "
        f"layers={ceb_layers} "
        f"bases={ceb_bases} "
        f"params={ceb_actual:,}"
    )

    print()

    print(
        "[PASS] Corrected "
        "Proposition 4 formulas "
        "match instantiated models."
    )

    print()

    print(
        "Capacity controls:"
    )

    for (
        name,
        item,
    ) in controls.items():

        cfg = item[
            "config"
        ]

        print(
            f"{name:<15s} "
            f"base={item['base_model']:<7s} "
            f"target={item['target']:<9s} "
            f"dim={cfg.get('dim')} "
            f"bases={cfg.get('bases', 'n/a')} "
            f"params={item['parameter_count']:,} "
            f"gap="
            f"{item['parameter_gap_percent']:+.4f}%"
        )

    print()

    print(
        "No training was performed."
    )

    print(
        "plan=",
        (
            OUT_DIR
            / "capacity_control_plan.json"
        ).resolve(),
    )

    print()

    print(
        "[PASS] CAPACITY-MATCHED "
        "CONTROL PREFLIGHT COMPLETED"
    )


if __name__ == "__main__":
    main()
