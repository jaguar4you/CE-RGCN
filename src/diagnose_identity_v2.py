from pathlib import Path
import json
import torch
import models

from kgdata import load_kg
from models import build_model
from engine import device_from_arg, set_seed


BSEED = 101
TSEED = 17


def load_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def load_state(path):
    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if "state_dict" in ckpt:
        return ckpt["state_dict"]

    return ckpt


def tensor_maxdiff(a, b):
    return float(
        torch.max(
            torch.abs(
                a.detach().cpu().float()
                - b.detach().cpu().float()
            )
        )
    )


def print_norm(name, tensor):
    value = float(
        torch.linalg.vector_norm(
            tensor.detach().cpu().float()
        )
    )

    print(
        f"{name:35s} norm = {value:.9e}"
    )


def main():

    device = device_from_arg("auto")

    print("=" * 76)
    print("IDENTITY-START DIAGNOSTIC")
    print("=" * 76)

    print("device:", device)
    print("models.py:", models.__file__)
    print(
        "benchmark:",
        BSEED,
        "training seed:",
        TSEED,
    )

    data = load_kg(
        Path(
            "data"
        )
        / f"seed_{BSEED}"
    )

    selected = load_json(
        "config/selected_configs.json"
    )

    complex_cfg = dict(
        selected["models"]
        ["ComplEx"]
        ["best_config"]
    )

    complex_cfg["max_epochs"] = 1000

    run_root = (
        Path("results/main_converged")
        / f"benchmark_{BSEED}"
        / f"train_{TSEED}"
    )

    complex_ckpt = (
        run_root
        / "ComplEx"
        / "checkpoint.pt"
    )

    if not complex_ckpt.exists():
        raise FileNotFoundError(
            complex_ckpt
        )

    set_seed(TSEED)

    complex_model = build_model(
        "ComplEx",
        data.num_entities,
        data.num_relations,
        complex_cfg,
    ).to(device)

    complex_model.load_state_dict(
        load_state(complex_ckpt)
    )

    complex_model.eval()

    warm_export = {
        k: v.detach().cpu().clone()
        for k, v
        in complex_model.export_complex().items()
    }

    complex_state = {
        k: v.detach().cpu()
        for k, v
        in complex_model.state_dict().items()
    }

    print()
    print(
        "ComplEx export keys:",
        sorted(warm_export.keys()),
    )

    for model_name in [
        "CE-RGCN",
        "CE-RGCN-B",
    ]:

        print()
        print("=" * 76)
        print(model_name)
        print("=" * 76)

        cfg = load_json(
            Path(
                "results/hpo_converged"
            )
            / model_name
            / "best_config.json"
        )

        cfg["max_epochs"] = 1000

        print("config:")
        print(json.dumps(
            cfg,
            indent=2
        ))

        set_seed(TSEED)

        ce = build_model(
            model_name,
            data.num_entities,
            data.num_relations,
            cfg,
            pretrained=warm_export,
        ).to(device)

        state = {
            k: v.detach().cpu()
            for k, v
            in ce.state_dict().items()
        }

        # ----------------------------------
        # 1. Check exact ComplEx transfer
        # ----------------------------------

        expected_entity = torch.cat(
            [
                complex_state["er.weight"],
                complex_state["ei.weight"],
            ],
            dim=1,
        )

        print()
        print("ComplEx -> CE copy check")
        print("-" * 76)

        print(
            "entity max abs diff =",
            f"{tensor_maxdiff(state['entity'], expected_entity):.9e}",
        )

        print(
            "rr max abs diff     =",
            f"{tensor_maxdiff(state['rr'], complex_state['rr.weight']):.9e}",
        )

        print(
            "ri max abs diff     =",
            f"{tensor_maxdiff(state['ri'], complex_state['ri.weight']):.9e}",
        )

        # ----------------------------------
        # 2. Check residual zero start
        # ----------------------------------

        print()
        print("Residual zero-start check")
        print("-" * 76)

        for layer in [0, 1]:

            print_norm(
                f"layers.{layer}.self_w",
                state[
                    f"layers.{layer}.self_w"
                ],
            )

            if model_name == "CE-RGCN":

                print_norm(
                    f"layers.{layer}.rel_w",
                    state[
                        f"layers.{layer}.rel_w"
                    ],
                )

            else:

                print_norm(
                    f"layers.{layer}.base",
                    state[
                        f"layers.{layer}.base"
                    ],
                )

                print_norm(
                    f"layers.{layer}.coeff",
                    state[
                        f"layers.{layer}.coeff"
                    ],
                )

                effective = torch.einsum(
                    "rb,bij->rij",
                    state[
                        f"layers.{layer}.coeff"
                    ].float(),
                    state[
                        f"layers.{layer}.base"
                    ].float(),
                )

                print_norm(
                    f"layers.{layer}.effective_W",
                    effective,
                )

        # ----------------------------------
        # 3. TRAIN MODE identity test
        # ----------------------------------

        ce.train()

        train_error = ce.identity_error(
            data,
            complex_model,
            1024,
        )

        print()
        print(
            "identity_error [TRAIN mode] =",
            f"{train_error:.9e}",
        )

        # ----------------------------------
        # 4. EVAL MODE identity test
        # ----------------------------------

        ce.eval()
        complex_model.eval()

        eval_error = ce.identity_error(
            data,
            complex_model,
            1024,
        )

        print(
            "identity_error [EVAL mode]  =",
            f"{eval_error:.9e}",
        )

        # ----------------------------------
        # Decision
        # ----------------------------------

        print()

        if eval_error < 1e-6:

            print(
                "DIAGNOSIS: PASS"
            )

            print(
                "Exact identity-start is preserved "
                "in evaluation mode."
            )

            if train_error >= 1e-6:
                print(
                    "Training-mode stochastic behavior "
                    "caused the previous precheck failure."
                )

        else:

            print(
                "DIAGNOSIS: FAIL"
            )

            print(
                "Identity-start is not preserved "
                "even in evaluation mode."
            )

            raise RuntimeError(
                f"{model_name}: eval-mode "
                f"identity error = "
                f"{eval_error:.9e}"
            )

        del ce

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print()
    print("=" * 76)
    print(
        "IDENTITY DIAGNOSTIC COMPLETED"
    )
    print("=" * 76)


if __name__ == "__main__":
    main()
