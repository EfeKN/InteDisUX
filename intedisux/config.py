"""YAML config loading and small shared helpers."""
import random
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path):
    """Read a YAML config file."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def output_dir(cfg):
    out = PROJECT_ROOT / cfg["experiment"]["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_device(cfg):
    name = cfg["experiment"]["device"]
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
