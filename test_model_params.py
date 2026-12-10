import json
from pathlib import Path

import torch

from env import AttrDict
from models.generator import PACE


PROJECT_ROOT = Path(__file__).resolve().parent


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_structure(model):
    print("\nModel structure:")
    print("=" * 50)
    print(f"Model class: {model.__class__.__name__}")
    print(f"Model module: {model.__class__.__module__}")
    print("\nMain submodules:")
    for name, module in model.named_children():
        print(f"  {name}: {module.__class__.__name__}")
    print("\nDetailed model:")
    print(model)


def test_model_parameters():
    config_path = PROJECT_ROOT / "config.json"
    with config_path.open("r") as f:
        config = json.load(f)

    h = AttrDict(config)
    print("Configuration:")
    print("=" * 30)
    for key, value in h.items():
        print(f"{key}: {value}")

    model = PACE(h)
    total_params = count_parameters(model)

    print(f"\nTotal parameters: {total_params:,}")
    print(f"Total parameters (million): {total_params / 1e6:.3f}M")
    print_model_structure(model)


if __name__ == "__main__":
    test_model_parameters()
