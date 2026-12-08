import sys
import importlib.metadata as metadata
from pathlib import Path

failed = False

print("============================================================")
print("CE-RGCN Python Environment Check")
print("============================================================")

print("\n=== Python ===")
print("Python:", sys.version.split()[0])
print("Python executable:", sys.executable)

print("\n=== Core packages ===")

packages = {}

try:
    import torch
    packages["PyTorch"] = torch.__version__
except Exception as exc:
    print("[FAIL] PyTorch:", exc)
    failed = True
    torch = None

try:
    import numpy
    packages["NumPy"] = numpy.__version__
except Exception as exc:
    print("[FAIL] NumPy:", exc)
    failed = True

try:
    import scipy
    packages["SciPy"] = scipy.__version__
except Exception as exc:
    print("[FAIL] SciPy:", exc)
    failed = True

try:
    import matplotlib
    packages["Matplotlib"] = matplotlib.__version__
except Exception as exc:
    print("[FAIL] Matplotlib:", exc)
    failed = True

try:
    import yaml
    packages["PyYAML"] = yaml.__version__
except Exception as exc:
    print("[FAIL] PyYAML:", exc)
    failed = True

try:
    packages["EasyDict"] = metadata.version("easydict")
except Exception as exc:
    print("[FAIL] EasyDict:", exc)
    failed = True

try:
    import torch_geometric
    packages["PyTorch Geometric"] = torch_geometric.__version__
except Exception as exc:
    print("[FAIL] PyTorch Geometric:", exc)
    failed = True

for name, version in packages.items():
    print(f"{name}: {version}")

print("\n=== CUDA ===")

if torch is None:
    print("[FAIL] CUDA check unavailable because PyTorch import failed.")
    failed = True
else:
    print("CUDA runtime:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

        try:
            x = torch.tensor(
                [1.0, 2.0, 3.0],
                device="cuda",
            )
            y = (x * x).sum()
            torch.cuda.synchronize()

            print("CUDA tensor test: PASS")
            print("Result:", y.item())

        except Exception as exc:
            print("[FAIL] CUDA tensor test:", exc)
            failed = True
    else:
        print("[FAIL] CUDA is not available.")
        failed = True

print("\n=== Repository files ===")

repo_root = Path(__file__).resolve().parent.parent

required_paths = [
    "config/hpo_space.json",
    "config/selected_configs.json",
    "config/nbfnet_selected_config.json",
    "config/relation_schema.json",
    "data/seed_101",
    "data/seed_211",
    "data/seed_307",
    "data/seed_401",
    "data/seed_503",
    "data/seed_701",
    "src/engine.py",
    "src/kgdata.py",
    "src/models.py",
    "src/nbfnet_native_scatter.py",
    "third_party/NBFNet-PyG/nbfnet",
    "third_party/NBFNet-PyG/LICENSE",
]

for relative_path in required_paths:
    path = repo_root / relative_path

    if path.exists():
        print(f"[OK]   {relative_path}")
    else:
        print(f"[MISS] {relative_path}")
        failed = True

print()

if failed:
    print("PYTHON ENVIRONMENT CHECK: FAIL")
    sys.exit(1)

print("PYTHON ENVIRONMENT CHECK: PASS")
sys.exit(0)
