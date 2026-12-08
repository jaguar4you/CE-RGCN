from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

from kgdata import load_kg
from models import build_model
from engine import device_from_arg, save_json, set_seed
from run_main_paired import run_and_save


BENCHMARK_SEEDS = [101, 211, 307, 401, 503]
TRAINING_SEEDS = [17, 43]

VARIANTS = [
    "CE-RGCN",
    "CE-RGCN-B",
]

COPY_TOL = 1.0e-7
ZERO_TOL = 1.0e-12


# ============================================================
# Basic I/O
# ============================================================

def load_json(path):
    path = Path(path)

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def load_state(path):
    path = Path(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if (
        isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
    ):
        return checkpoint["state_dict"]

    if isinstance(checkpoint, dict):
        return checkpoint

    raise RuntimeError(
        f"Cannot extract state_dict from: {path}"
    )


def cpu_state(model):
    return {
        key: value.detach().cpu().clone()
        for key, value
        in model.state_dict().items()
    }


def write_csv(path, rows):
    if not rows:
        return

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# ComplEx export
# ============================================================

def export_complex(model):
    """
    Used only for the ComplEx model.

    The verified ComplEx implementation exports:
      entity_real
      entity_imag
      relation_real
      relation_imag

    CE-RGCN and CE-RGCN-B are never required to implement
    export_complex().
    """

    if not hasattr(
        model,
        "export_complex",
    ):
        raise RuntimeError(
            "ComplEx model does not implement "
            "export_complex()."
        )

    exported = model.export_complex()

    required = {
        "entity_real",
        "entity_imag",
        "relation_real",
        "relation_imag",
    }

    missing = (
        required
        - set(exported.keys())
    )

    if missing:
        raise RuntimeError(
            "ComplEx export is missing keys: "
            f"{sorted(missing)}"
        )

    return {
        key: value.detach().cpu().clone()
        for key, value
        in exported.items()
    }


# ============================================================
# CE state validation
# ============================================================

def required_ce_keys(model_name):
    common = {
        "entity",
        "rr",
        "ri",
        "layers.0.self_w",
        "layers.1.self_w",
    }

    if model_name == "CE-RGCN":
        return common | {
            "layers.0.rel_w",
            "layers.1.rel_w",
        }

    if model_name == "CE-RGCN-B":
        return common | {
            "layers.0.base",
            "layers.0.coeff",
            "layers.1.base",
            "layers.1.coeff",
        }

    raise ValueError(
        f"Unknown CE model: {model_name}"
    )


def verify_ce_shapes(
    model_name,
    state,
    num_entities,
    num_relations,
    dim,
    bases=None,
):
    missing = (
        required_ce_keys(model_name)
        - set(state.keys())
    )

    if missing:
        raise RuntimeError(
            f"{model_name}: missing state keys: "
            f"{sorted(missing)}"
        )

    expected_entity = (
        num_entities,
        2 * dim,
    )

    expected_relation = (
        num_relations,
        dim,
    )

    if tuple(
        state["entity"].shape
    ) != expected_entity:
        raise RuntimeError(
            f"{model_name}: entity shape "
            f"{tuple(state['entity'].shape)} "
            f"!= {expected_entity}"
        )

    for key in [
        "rr",
        "ri",
    ]:
        if tuple(
            state[key].shape
        ) != expected_relation:
            raise RuntimeError(
                f"{model_name}: {key} shape "
                f"{tuple(state[key].shape)} "
                f"!= {expected_relation}"
            )

    encoder_relations = (
        2 * num_relations
    )

    if model_name == "CE-RGCN":

        expected_rel_w = (
            encoder_relations,
            2 * dim,
            2 * dim,
        )

        for layer in [0, 1]:

            key = (
                f"layers.{layer}.rel_w"
            )

            if tuple(
                state[key].shape
            ) != expected_rel_w:
                raise RuntimeError(
                    f"{model_name}: {key} shape "
                    f"{tuple(state[key].shape)} "
                    f"!= {expected_rel_w}"
                )

    elif model_name == "CE-RGCN-B":

        if bases is None:
            raise RuntimeError(
                "CE-RGCN-B requires "
                "the number of bases."
            )

        expected_coeff = (
            encoder_relations,
            bases,
        )

        expected_base = (
            bases,
            2 * dim,
            2 * dim,
        )

        for layer in [0, 1]:

            coeff_key = (
                f"layers.{layer}.coeff"
            )

            base_key = (
                f"layers.{layer}.base"
            )

            if tuple(
                state[coeff_key].shape
            ) != expected_coeff:
                raise RuntimeError(
                    f"{model_name}: "
                    f"{coeff_key} shape "
                    f"{tuple(state[coeff_key].shape)} "
                    f"!= {expected_coeff}"
                )

            if tuple(
                state[base_key].shape
            ) != expected_base:
                raise RuntimeError(
                    f"{model_name}: "
                    f"{base_key} shape "
                    f"{tuple(state[base_key].shape)} "
                    f"!= {expected_base}"
                )


# ============================================================
# Exact warm-start verification
# ============================================================

def max_abs_diff(a, b):
    if a.shape != b.shape:
        raise RuntimeError(
            "Tensor shape mismatch: "
            f"{tuple(a.shape)} vs "
            f"{tuple(b.shape)}"
        )

    return float(
        torch.max(
            torch.abs(
                a.detach()
                .cpu()
                .float()
                - b.detach()
                .cpu()
                .float()
            )
        )
    )


def tensor_max_abs(tensor):
    return float(
        torch.max(
            torch.abs(
                tensor.detach()
                .cpu()
                .float()
            )
        )
    )


def effective_relation_operator(
    model_name,
    state,
    layer,
):
    if model_name == "CE-RGCN":

        return (
            state[
                f"layers.{layer}.rel_w"
            ]
            .detach()
            .cpu()
            .float()
        )

    if model_name == "CE-RGCN-B":

        base = (
            state[
                f"layers.{layer}.base"
            ]
            .detach()
            .cpu()
            .float()
        )

        coeff = (
            state[
                f"layers.{layer}.coeff"
            ]
            .detach()
            .cpu()
            .float()
        )

        return torch.einsum(
            "rb,bij->rij",
            coeff,
            base,
        )

    raise ValueError(
        f"Unknown model: {model_name}"
    )


def verify_identity_start_from_state(
    model_name,
    ce_state,
    complex_state,
):
    """
    Directly verifies the mathematical identity-start conditions.

    ComplEx:
      er.weight, ei.weight
      rr.weight, ri.weight

    CE:
      entity = concat(er, ei)
      rr     = rr.weight
      ri     = ri.weight

    Residual encoder:
      self_w = 0
      effective relation operator = 0
    """

    expected_entity = torch.cat(
        [
            complex_state[
                "er.weight"
            ],
            complex_state[
                "ei.weight"
            ],
        ],
        dim=1,
    )

    entity_copy_error = max_abs_diff(
        ce_state["entity"],
        expected_entity,
    )

    rr_copy_error = max_abs_diff(
        ce_state["rr"],
        complex_state["rr.weight"],
    )

    ri_copy_error = max_abs_diff(
        ce_state["ri"],
        complex_state["ri.weight"],
    )

    copy_error = max(
        entity_copy_error,
        rr_copy_error,
        ri_copy_error,
    )

    if copy_error > COPY_TOL:
        raise RuntimeError(
            f"{model_name}: ComplEx-to-CE "
            "copy verification failed: "
            f"entity={entity_copy_error:.3e}, "
            f"rr={rr_copy_error:.3e}, "
            f"ri={ri_copy_error:.3e}"
        )

    zero_results = {}

    for layer in [0, 1]:

        self_key = (
            f"layers.{layer}.self_w"
        )

        self_error = tensor_max_abs(
            ce_state[self_key]
        )

        effective = (
            effective_relation_operator(
                model_name,
                ce_state,
                layer,
            )
        )

        relation_error = tensor_max_abs(
            effective
        )

        zero_results[
            f"layer_{layer}"
        ] = {
            "self_w_max_abs":
                self_error,

            "effective_relation_max_abs":
                relation_error,
        }

        if self_error > ZERO_TOL:
            raise RuntimeError(
                f"{model_name}: "
                f"{self_key} is not zero: "
                f"{self_error:.3e}"
            )

        if relation_error > ZERO_TOL:
            raise RuntimeError(
                f"{model_name}: "
                f"layer {layer} effective "
                "relation operator is not zero: "
                f"{relation_error:.3e}"
            )

    return {
        "entity_copy_max_abs":
            entity_copy_error,

        "rr_copy_max_abs":
            rr_copy_error,

        "ri_copy_max_abs":
            ri_copy_error,

        "layers":
            zero_results,
    }


# ============================================================
# Embedding drift
# ============================================================

def vector_drift(
    initial,
    final,
):
    initial = (
        initial.detach()
        .cpu()
        .float()
        .reshape(
            initial.shape[0],
            -1,
        )
    )

    final = (
        final.detach()
        .cpu()
        .float()
        .reshape(
            final.shape[0],
            -1,
        )
    )

    if initial.shape != final.shape:
        raise RuntimeError(
            "Drift shape mismatch: "
            f"{tuple(initial.shape)} vs "
            f"{tuple(final.shape)}"
        )

    cosine = F.cosine_similarity(
        initial,
        final,
        dim=1,
        eps=1.0e-12,
    )

    delta = torch.linalg.vector_norm(
        final - initial,
        dim=1,
    )

    initial_norm = (
        torch.linalg.vector_norm(
            initial,
            dim=1,
        )
    )

    normalized_l2 = (
        delta
        / (
            initial_norm
            + 1.0e-12
        )
    )

    return {
        "cosine_mean":
            float(
                cosine.mean()
            ),

        "cosine_median":
            float(
                cosine.median()
            ),

        "normalized_l2_mean":
            float(
                normalized_l2.mean()
            ),

        "normalized_l2_median":
            float(
                normalized_l2.median()
            ),

        "absolute_l2_mean":
            float(
                delta.mean()
            ),

        "absolute_l2_median":
            float(
                delta.median()
            ),
    }


def relation_embedding(state):
    return torch.cat(
        [
            state["rr"]
            .detach()
            .cpu()
            .float(),

            state["ri"]
            .detach()
            .cpu()
            .float(),
        ],
        dim=1,
    )


# ============================================================
# Parameter drift
# ============================================================

def parameter_drift_rows(
    model_name,
    benchmark_seed,
    training_seed,
    initial_state,
    final_state,
):
    rows = []

    for key in sorted(
        initial_state.keys()
    ):

        if key not in final_state:
            continue

        initial = (
            initial_state[key]
            .detach()
            .cpu()
            .float()
        )

        final = (
            final_state[key]
            .detach()
            .cpu()
            .float()
        )

        if initial.shape != final.shape:
            continue

        delta = (
            final - initial
        )

        initial_norm = float(
            torch.linalg.vector_norm(
                initial.reshape(-1)
            )
        )

        final_norm = float(
            torch.linalg.vector_norm(
                final.reshape(-1)
            )
        )

        delta_norm = float(
            torch.linalg.vector_norm(
                delta.reshape(-1)
            )
        )

        numel = int(
            initial.numel()
        )

        rms_change = (
            delta_norm
            / math.sqrt(
                max(numel, 1)
            )
        )

        if initial_norm > 1.0e-12:
            relative_change = (
                delta_norm
                / initial_norm
            )
        else:
            relative_change = float(
                "nan"
            )

        rows.append(
            {
                "benchmark_seed":
                    benchmark_seed,

                "training_seed":
                    training_seed,

                "model":
                    model_name,

                "parameter":
                    key,

                "numel":
                    numel,

                "initial_frobenius":
                    initial_norm,

                "final_frobenius":
                    final_norm,

                "delta_frobenius":
                    delta_norm,

                "rms_parameter_change":
                    rms_change,

                "relative_change":
                    relative_change,

                "initial_is_zero":
                    bool(
                        initial_norm
                        <= 1.0e-12
                    ),
            }
        )

    return rows


def operator_drift_row(
    model_name,
    benchmark_seed,
    training_seed,
    layer,
    initial_state,
    final_state,
):
    initial = (
        effective_relation_operator(
            model_name,
            initial_state,
            layer,
        )
    )

    final = (
        effective_relation_operator(
            model_name,
            final_state,
            layer,
        )
    )

    delta = (
        final - initial
    )

    initial_flat = (
        initial.reshape(
            initial.shape[0],
            -1,
        )
    )

    final_flat = (
        final.reshape(
            final.shape[0],
            -1,
        )
    )

    delta_flat = (
        delta.reshape(
            delta.shape[0],
            -1,
        )
    )

    per_relation_delta = (
        torch.linalg.vector_norm(
            delta_flat,
            dim=1,
        )
    )

    per_relation_final = (
        torch.linalg.vector_norm(
            final_flat,
            dim=1,
        )
    )

    return {
        "benchmark_seed":
            benchmark_seed,

        "training_seed":
            training_seed,

        "model":
            model_name,

        "layer":
            layer,

        "initial_operator_frobenius":
            float(
                torch.linalg.vector_norm(
                    initial_flat
                )
            ),

        "final_operator_frobenius":
            float(
                torch.linalg.vector_norm(
                    final_flat
                )
            ),

        "delta_operator_frobenius":
            float(
                torch.linalg.vector_norm(
                    delta_flat
                )
            ),

        "mean_relation_delta_frobenius":
            float(
                per_relation_delta.mean()
            ),

        "median_relation_delta_frobenius":
            float(
                per_relation_delta.median()
            ),

        "mean_final_relation_frobenius":
            float(
                per_relation_final.mean()
            ),
    }


# ============================================================
# Statistics
# ============================================================

def bootstrap_ci(
    values,
    n_boot=20000,
):
    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) == 0:
        return (
            float("nan"),
            float("nan"),
        )

    rng = np.random.default_rng(
        20261105
    )

    indices = rng.integers(
        0,
        len(values),
        size=(
            n_boot,
            len(values),
        ),
    )

    boot_means = (
        values[
            indices
        ].mean(
            axis=1
        )
    )

    return (
        float(
            np.quantile(
                boot_means,
                0.025,
            )
        ),

        float(
            np.quantile(
                boot_means,
                0.975,
            )
        ),
    )


def rank_biserial(
    differences,
):
    differences = np.asarray(
        differences,
        dtype=float,
    )

    differences = (
        differences[
            differences != 0
        ]
    )

    if len(differences) == 0:
        return 0.0

    absolute = np.abs(
        differences
    )

    order = np.argsort(
        absolute
    )

    ranks = np.empty(
        len(differences),
        dtype=float,
    )

    i = 0

    while i < len(differences):

        j = i + 1

        while (
            j < len(differences)
            and absolute[
                order[j]
            ]
            == absolute[
                order[i]
            ]
        ):
            j += 1

        average_rank = (
            i + 1 + j
        ) / 2.0

        ranks[
            order[i:j]
        ] = average_rank

        i = j

    positive = float(
        ranks[
            differences > 0
        ].sum()
    )

    negative = float(
        ranks[
            differences < 0
        ].sum()
    )

    denominator = (
        positive + negative
    )

    if denominator == 0:
        return 0.0

    return (
        positive - negative
    ) / denominator


# ============================================================
# Configuration
# ============================================================

def load_experiment_configs(
    selected_configs_path,
    hpo_converged_root,
):
    selected = load_json(
        selected_configs_path
    )

    complex_cfg = dict(
        selected[
            "models"
        ][
            "ComplEx"
        ][
            "best_config"
        ]
    )

    complex_cfg[
        "max_epochs"
    ] = 1000

    ce_configs = {}

    for name in VARIANTS:

        cfg = load_json(
            Path(
                hpo_converged_root
            )
            / name
            / "best_config.json"
        )

        cfg = dict(cfg)

        cfg[
            "max_epochs"
        ] = 1000

        ce_configs[name] = cfg

    complex_dim = int(
        complex_cfg["dim"]
    )

    for name in VARIANTS:

        ce_dim = int(
            ce_configs[name]["dim"]
        )

        if ce_dim != complex_dim:

            raise RuntimeError(
                f"{name}: dim={ce_dim} "
                f"does not match ComplEx "
                f"dim={complex_dim}."
            )

    return (
        complex_cfg,
        ce_configs,
    )


# ============================================================
# Precheck
# ============================================================

def precheck(
    data_root,
    warm_main_root,
    complex_cfg,
    ce_configs,
    device,
):
    print()
    print("=" * 76)
    print("MECHANISM V2 PRECHECK")
    print("=" * 76)

    # --------------------------------------------------------
    # Verify all required completed checkpoints exist.
    # --------------------------------------------------------

    missing = []

    for benchmark_seed in BENCHMARK_SEEDS:

        for training_seed in TRAINING_SEEDS:

            run_root = (
                Path(
                    warm_main_root
                )
                / f"benchmark_{benchmark_seed}"
                / f"train_{training_seed}"
            )

            for model_name in [
                "ComplEx",
                "CE-RGCN",
                "CE-RGCN-B",
            ]:

                checkpoint = (
                    run_root
                    / model_name
                    / "checkpoint.pt"
                )

                metrics = (
                    run_root
                    / model_name
                    / "metrics.json"
                )

                if not checkpoint.exists():
                    missing.append(
                        str(checkpoint)
                    )

                if not metrics.exists():
                    missing.append(
                        str(metrics)
                    )

    if missing:
        raise FileNotFoundError(
            "Required completed results "
            "are missing:\n"
            + "\n".join(
                missing
            )
        )

    # --------------------------------------------------------
    # One exact structural test before any training.
    # --------------------------------------------------------

    benchmark_seed = 101
    training_seed = 17

    data = load_kg(
        Path(data_root)
        / f"seed_{benchmark_seed}"
    )

    run_root = (
        Path(
            warm_main_root
        )
        / f"benchmark_{benchmark_seed}"
        / f"train_{training_seed}"
    )

    set_seed(
        training_seed
    )

    complex_model = build_model(
        "ComplEx",
        data.num_entities,
        data.num_relations,
        complex_cfg,
    ).to(device)

    complex_model.load_state_dict(
        load_state(
            run_root
            / "ComplEx"
            / "checkpoint.pt"
        )
    )

    complex_model.eval()

    complex_state = cpu_state(
        complex_model
    )

    warm_export = export_complex(
        complex_model
    )

    for model_name in VARIANTS:

        config = ce_configs[
            model_name
        ]

        set_seed(
            training_seed
        )

        ce_model = build_model(
            model_name,
            data.num_entities,
            data.num_relations,
            config,
            pretrained=warm_export,
        ).to(device)

        ce_model.eval()

        initial_state = cpu_state(
            ce_model
        )

        verify_ce_shapes(
            model_name,
            initial_state,
            data.num_entities,
            data.num_relations,
            int(config["dim"]),
            int(
                config.get(
                    "bases",
                    0,
                )
            )
            if model_name
            == "CE-RGCN-B"
            else None,
        )

        verification = (
            verify_identity_start_from_state(
                model_name,
                initial_state,
                complex_state,
            )
        )

        final_state = load_state(
            run_root
            / model_name
            / "checkpoint.pt"
        )

        verify_ce_shapes(
            model_name,
            final_state,
            data.num_entities,
            data.num_relations,
            int(config["dim"]),
            int(
                config.get(
                    "bases",
                    0,
                )
            )
            if model_name
            == "CE-RGCN-B"
            else None,
        )

        # Verify that drift functions work before training.
        _ = vector_drift(
            initial_state["entity"],
            final_state["entity"],
        )

        _ = vector_drift(
            relation_embedding(
                initial_state
            ),
            relation_embedding(
                final_state
            ),
        )

        for layer in [0, 1]:

            _ = operator_drift_row(
                model_name,
                benchmark_seed,
                training_seed,
                layer,
                initial_state,
                final_state,
            )

        print(
            f"{model_name}: "
            "PRECHECK PASS"
        )

        print(
            "  copy error:"
            f" entity="
            f"{verification['entity_copy_max_abs']:.3e},"
            f" rr="
            f"{verification['rr_copy_max_abs']:.3e},"
            f" ri="
            f"{verification['ri_copy_max_abs']:.3e}"
        )

        for layer_name, values in (
            verification[
                "layers"
            ].items()
        ):

            print(
                f"  {layer_name}: "
                f"self_w="
                f"{values['self_w_max_abs']:.3e}, "
                f"effective_W="
                f"{values['effective_relation_max_abs']:.3e}"
            )

        del ce_model

    del complex_model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print()
    print(
        "MECHANISM V2 PRECHECK PASSED"
    )
    print("=" * 76)


# ============================================================
# Main mechanism analysis
# ============================================================

def run_mechanism_analysis(
    args,
    complex_cfg,
    ce_configs,
    device,
):
    out_root = Path(
        args.out
    )

    ablation_root = (
        out_root
        / "warm_start_ablation"
    )

    drift_root = (
        out_root
        / "embedding_drift"
    )

    drift_rows = []
    parameter_rows = []
    operator_rows = []

    print()
    print("=" * 76)
    print("CE-RGCN MECHANISM ANALYSIS V2")
    print("=" * 76)
    print("device:", device)

    for benchmark_seed in BENCHMARK_SEEDS:

        data = load_kg(
            Path(
                args.data_root
            )
            / f"seed_{benchmark_seed}"
        )

        for training_seed in TRAINING_SEEDS:

            print()
            print("=" * 76)

            print(
                f"benchmark="
                f"{benchmark_seed} "
                f"training_seed="
                f"{training_seed}"
            )

            print("=" * 76)

            warm_run_root = (
                Path(
                    args.warm_main
                )
                / f"benchmark_{benchmark_seed}"
                / f"train_{training_seed}"
            )

            # ==================================================
            # Exact converged ComplEx used for this paired run
            # ==================================================

            set_seed(
                training_seed
            )

            complex_model = build_model(
                "ComplEx",
                data.num_entities,
                data.num_relations,
                complex_cfg,
            ).to(device)

            complex_model.load_state_dict(
                load_state(
                    warm_run_root
                    / "ComplEx"
                    / "checkpoint.pt"
                )
            )

            complex_model.eval()

            complex_state = cpu_state(
                complex_model
            )

            warm_export = export_complex(
                complex_model
            )

            # ==================================================
            # CE variants
            # ==================================================

            for model_name in VARIANTS:

                config = ce_configs[
                    model_name
                ]

                print(
                    f"[DRIFT] "
                    f"{model_name}",
                    flush=True,
                )

                # ----------------------------------------------
                # Reconstruct the exact epoch-zero CE state
                # ----------------------------------------------

                set_seed(
                    training_seed
                )

                initial_model = build_model(
                    model_name,
                    data.num_entities,
                    data.num_relations,
                    config,
                    pretrained=warm_export,
                ).to(device)

                initial_model.eval()

                initial_state = cpu_state(
                    initial_model
                )

                verify_ce_shapes(
                    model_name,
                    initial_state,
                    data.num_entities,
                    data.num_relations,
                    int(
                        config["dim"]
                    ),
                    int(
                        config.get(
                            "bases",
                            0,
                        )
                    )
                    if model_name
                    == "CE-RGCN-B"
                    else None,
                )

                identity_verification = (
                    verify_identity_start_from_state(
                        model_name,
                        initial_state,
                        complex_state,
                    )
                )

                # ----------------------------------------------
                # Load completed trained CE checkpoint
                # ----------------------------------------------

                final_state = load_state(
                    warm_run_root
                    / model_name
                    / "checkpoint.pt"
                )

                verify_ce_shapes(
                    model_name,
                    final_state,
                    data.num_entities,
                    data.num_relations,
                    int(
                        config["dim"]
                    ),
                    int(
                        config.get(
                            "bases",
                            0,
                        )
                    )
                    if model_name
                    == "CE-RGCN-B"
                    else None,
                )

                # ----------------------------------------------
                # Entity embedding drift
                # ----------------------------------------------

                entity_stats = (
                    vector_drift(
                        initial_state[
                            "entity"
                        ],
                        final_state[
                            "entity"
                        ],
                    )
                )

                # ----------------------------------------------
                # Relation embedding drift
                # ----------------------------------------------

                relation_stats = (
                    vector_drift(
                        relation_embedding(
                            initial_state
                        ),
                        relation_embedding(
                            final_state
                        ),
                    )
                )

                drift_rows.append(
                    {
                        "benchmark_seed":
                            benchmark_seed,

                        "training_seed":
                            training_seed,

                        "model":
                            model_name,

                        "entity_copy_max_abs":
                            identity_verification[
                                "entity_copy_max_abs"
                            ],

                        "rr_copy_max_abs":
                            identity_verification[
                                "rr_copy_max_abs"
                            ],

                        "ri_copy_max_abs":
                            identity_verification[
                                "ri_copy_max_abs"
                            ],

                        "entity_cosine_mean":
                            entity_stats[
                                "cosine_mean"
                            ],

                        "entity_cosine_median":
                            entity_stats[
                                "cosine_median"
                            ],

                        "entity_normalized_l2_mean":
                            entity_stats[
                                "normalized_l2_mean"
                            ],

                        "entity_normalized_l2_median":
                            entity_stats[
                                "normalized_l2_median"
                            ],

                        "entity_absolute_l2_mean":
                            entity_stats[
                                "absolute_l2_mean"
                            ],

                        "relation_cosine_mean":
                            relation_stats[
                                "cosine_mean"
                            ],

                        "relation_cosine_median":
                            relation_stats[
                                "cosine_median"
                            ],

                        "relation_normalized_l2_mean":
                            relation_stats[
                                "normalized_l2_mean"
                            ],

                        "relation_normalized_l2_median":
                            relation_stats[
                                "normalized_l2_median"
                            ],

                        "relation_absolute_l2_mean":
                            relation_stats[
                                "absolute_l2_mean"
                            ],
                    }
                )

                parameter_rows.extend(
                    parameter_drift_rows(
                        model_name,
                        benchmark_seed,
                        training_seed,
                        initial_state,
                        final_state,
                    )
                )

                for layer in [0, 1]:

                    operator_rows.append(
                        operator_drift_row(
                            model_name,
                            benchmark_seed,
                            training_seed,
                            layer,
                            initial_state,
                            final_state,
                        )
                    )

                del initial_model

                if device.type == "cuda":
                    torch.cuda.empty_cache()

                # ==============================================
                # Random-initialization ablation
                # ==============================================

                print(
                    f"[ABLATION] "
                    f"{model_name} "
                    "random-init",
                    flush=True,
                )

                random_out = (
                    ablation_root
                    / "random_init"
                    / f"benchmark_{benchmark_seed}"
                    / f"train_{training_seed}"
                    / model_name
                )

                set_seed(
                    training_seed
                )

                random_complex = build_model(
                    "ComplEx",
                    data.num_entities,
                    data.num_relations,
                    complex_cfg,
                ).to(device)

                random_complex.eval()

                random_complex_state = (
                    cpu_state(
                        random_complex
                    )
                )

                random_export = (
                    export_complex(
                        random_complex
                    )
                )

                # ----------------------------------------------
                # Verify random CE still begins as the exact
                # random ComplEx solution with zero CE residual.
                # ----------------------------------------------

                set_seed(
                    training_seed
                )

                random_probe = build_model(
                    model_name,
                    data.num_entities,
                    data.num_relations,
                    config,
                    pretrained=random_export,
                ).to(device)

                random_probe.eval()

                random_probe_state = (
                    cpu_state(
                        random_probe
                    )
                )

                verify_ce_shapes(
                    model_name,
                    random_probe_state,
                    data.num_entities,
                    data.num_relations,
                    int(
                        config["dim"]
                    ),
                    int(
                        config.get(
                            "bases",
                            0,
                        )
                    )
                    if model_name
                    == "CE-RGCN-B"
                    else None,
                )

                random_verification = (
                    verify_identity_start_from_state(
                        model_name,
                        random_probe_state,
                        random_complex_state,
                    )
                )

                del random_probe

                if device.type == "cuda":
                    torch.cuda.empty_cache()

                # ----------------------------------------------
                # run_and_save is resumable. Completed random
                # runs are skipped by the existing harness.
                # ----------------------------------------------

                run_and_save(
                    model_name,
                    data,
                    config,
                    training_seed,
                    device,
                    random_out,
                    pretrained=random_export,
                )

                metrics_path = (
                    random_out
                    / "metrics.json"
                )

                if not metrics_path.exists():
                    raise RuntimeError(
                        "Random-init run did not "
                        f"produce metrics: "
                        f"{metrics_path}"
                    )

                metrics = load_json(
                    metrics_path
                )

                metrics[
                    "initialization"
                ] = (
                    "untrained_random_complex"
                )

                metrics[
                    "identity_start_verification"
                ] = random_verification

                save_json(
                    metrics_path,
                    metrics,
                )

                del random_complex

                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del complex_model

            if device.type == "cuda":
                torch.cuda.empty_cache()

            # --------------------------------------------------
            # Preserve diagnostic results after every pair.
            # --------------------------------------------------

            write_csv(
                drift_root
                / "run_level.csv",
                drift_rows,
            )

            write_csv(
                drift_root
                / "layer_parameter_drift.csv",
                parameter_rows,
            )

            write_csv(
                drift_root
                / "effective_operator_drift.csv",
                operator_rows,
            )

    # ========================================================
    # Warm-start ablation statistics
    # ========================================================

    run_level_ablation = []
    statistical_rows = []

    for model_name in VARIANTS:

        warm_values = []
        random_values = []

        for benchmark_seed in BENCHMARK_SEEDS:

            for training_seed in TRAINING_SEEDS:

                warm_metrics = load_json(
                    Path(
                        args.warm_main
                    )
                    / f"benchmark_{benchmark_seed}"
                    / f"train_{training_seed}"
                    / model_name
                    / "metrics.json"
                )

                random_metrics = load_json(
                    ablation_root
                    / "random_init"
                    / f"benchmark_{benchmark_seed}"
                    / f"train_{training_seed}"
                    / model_name
                    / "metrics.json"
                )

                warm_mrr = float(
                    warm_metrics[
                        "unconstrained"
                    ][
                        "MRR"
                    ]
                )

                random_mrr = float(
                    random_metrics[
                        "unconstrained"
                    ][
                        "MRR"
                    ]
                )

                warm_values.append(
                    warm_mrr
                )

                random_values.append(
                    random_mrr
                )

                run_level_ablation.append(
                    {
                        "benchmark_seed":
                            benchmark_seed,

                        "training_seed":
                            training_seed,

                        "model":
                            model_name,

                        "warm_MRR":
                            warm_mrr,

                        "random_MRR":
                            random_mrr,

                        "difference":
                            warm_mrr
                            - random_mrr,
                    }
                )

        warm = np.asarray(
            warm_values,
            dtype=float,
        )

        random = np.asarray(
            random_values,
            dtype=float,
        )

        difference = (
            warm - random
        )

        ci_low, ci_high = (
            bootstrap_ci(
                difference
            )
        )

        try:

            result = wilcoxon(
                warm,
                random,
                alternative="two-sided",
                zero_method="wilcox",
                method="auto",
            )

            statistic = float(
                result.statistic
            )

            p_value = float(
                result.pvalue
            )

        except ValueError:

            statistic = 0.0
            p_value = 1.0

        statistical_rows.append(
            {
                "model":
                    model_name,

                "n_pairs":
                    len(
                        difference
                    ),

                "warm_MRR_mean":
                    float(
                        warm.mean()
                    ),

                "warm_MRR_sd":
                    float(
                        warm.std(
                            ddof=1
                        )
                    ),

                "random_MRR_mean":
                    float(
                        random.mean()
                    ),

                "random_MRR_sd":
                    float(
                        random.std(
                            ddof=1
                        )
                    ),

                "paired_mean_difference":
                    float(
                        difference.mean()
                    ),

                "bootstrap_95CI_low":
                    ci_low,

                "bootstrap_95CI_high":
                    ci_high,

                "wilcoxon_statistic":
                    statistic,

                "wilcoxon_p_two_sided":
                    p_value,

                "rank_biserial_effect_size":
                    rank_biserial(
                        difference
                    ),
            }
        )

    write_csv(
        ablation_root
        / "run_level.csv",
        run_level_ablation,
    )

    write_csv(
        ablation_root
        / "pairwise_tests.csv",
        statistical_rows,
    )

    # ========================================================
    # Embedding-drift aggregation
    # ========================================================

    aggregate_rows = []

    metrics_to_aggregate = [
        "entity_cosine_mean",
        "entity_normalized_l2_mean",
        "entity_absolute_l2_mean",
        "relation_cosine_mean",
        "relation_normalized_l2_mean",
        "relation_absolute_l2_mean",
    ]

    for model_name in VARIANTS:

        subset = [
            row
            for row
            in drift_rows
            if row["model"]
            == model_name
        ]

        for metric in (
            metrics_to_aggregate
        ):

            values = np.asarray(
                [
                    row[metric]
                    for row
                    in subset
                ],
                dtype=float,
            )

            aggregate_rows.append(
                {
                    "model":
                        model_name,

                    "metric":
                        metric,

                    "n":
                        len(values),

                    "mean":
                        float(
                            values.mean()
                        ),

                    "sd":
                        float(
                            values.std(
                                ddof=1
                            )
                        ),

                    "median":
                        float(
                            np.median(
                                values
                            )
                        ),

                    "min":
                        float(
                            values.min()
                        ),

                    "max":
                        float(
                            values.max()
                        ),
                }
            )

    write_csv(
        drift_root
        / "aggregate.csv",
        aggregate_rows,
    )

    # ========================================================
    # Protocol provenance
    # ========================================================

    protocol = {
        "benchmark_seeds":
            BENCHMARK_SEEDS,

        "training_seeds":
            TRAINING_SEEDS,

        "paired_runs_per_model":
            len(
                BENCHMARK_SEEDS
            )
            * len(
                TRAINING_SEEDS
            ),

        "models":
            VARIANTS,

        "warm_start":
            (
                "Converged pretrained "
                "ComplEx checkpoint from "
                "results/main_converged."
            ),

        "random_control":
            (
                "Untrained random ComplEx "
                "initialization with the same "
                "CE architecture and zero-start "
                "relational residual encoder."
            ),

        "identity_start_verification":
            (
                "Direct parameter verification: "
                "entity/rr/ri exact copy plus "
                "zero self-loop and zero effective "
                "relation operators."
            ),

        "ce_checkpoint_structure":
            {
                "CE-RGCN": [
                    "entity",
                    "rr",
                    "ri",
                    "layers.0.self_w",
                    "layers.0.rel_w",
                    "layers.1.self_w",
                    "layers.1.rel_w",
                ],

                "CE-RGCN-B": [
                    "entity",
                    "rr",
                    "ri",
                    "layers.0.self_w",
                    "layers.0.base",
                    "layers.0.coeff",
                    "layers.1.self_w",
                    "layers.1.base",
                    "layers.1.coeff",
                ],
            },

        "test_used_for_hyperparameter_selection":
            False,
    }

    save_json(
        out_root
        / "protocol.json",
        protocol,
    )

    print()
    print("=" * 76)
    print(
        "MECHANISM V2 COMPLETED"
    )
    print("=" * 76)

    print()
    print(
        "Warm-start statistics:"
    )

    print(
        ablation_root
        / "pairwise_tests.csv"
    )

    print()
    print(
        "Embedding drift aggregate:"
    )

    print(
        drift_root
        / "aggregate.csv"
    )

    print()
    print(
        "Layer parameter drift:"
    )

    print(
        drift_root
        / "layer_parameter_drift.csv"
    )

    print()
    print(
        "Effective operator drift:"
    )

    print(
        drift_root
        / "effective_operator_drift.csv"
    )


# ============================================================
# Entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        default=(
            "data"
        ),
    )

    parser.add_argument(
        "--selected-configs",
        default=(
            "config/selected_configs.json"
        ),
    )

    parser.add_argument(
        "--hpo-converged",
        default=(
            "results/hpo_converged"
        ),
    )

    parser.add_argument(
        "--warm-main",
        default=(
            "results/main_converged"
        ),
    )

    parser.add_argument(
        "--out",
        default=(
            "results/mechanism_v2"
        ),
    )

    parser.add_argument(
        "--device",
        default="auto",
    )

    args = parser.parse_args()

    device = device_from_arg(
        args.device
    )

    (
        complex_cfg,
        ce_configs,
    ) = load_experiment_configs(
        args.selected_configs,
        args.hpo_converged,
    )

    # --------------------------------------------------------
    # Nothing is trained until this passes.
    # --------------------------------------------------------

    precheck(
        args.data_root,
        args.warm_main,
        complex_cfg,
        ce_configs,
        device,
    )

    # --------------------------------------------------------
    # Mechanism experiment
    # --------------------------------------------------------

    run_mechanism_analysis(
        args,
        complex_cfg,
        ce_configs,
        device,
    )


if __name__ == "__main__":
    main()
