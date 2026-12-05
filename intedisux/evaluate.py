"""Explain the test set with every method and store per-instance results as JSON.

A result file is reused if it was produced with the same settings, so an
interrupted run can simply be started again.
"""
import copy
import json
import time

import numpy as np

from .config import get_device, output_dir
from .data import load_dataset
from .explain.registry import explain
from .metrics import faithfulness, rank_match
from .train import checkpoint_path, load_trained


def _settings(cfg, dataset, model_name, seed):
    """Everything that changes the numbers in a result file."""
    checkpoint = json.loads(checkpoint_path(cfg, dataset, model_name, seed).with_suffix(".json").read_text())
    return {"explain": {k: v for k, v in cfg["explain"].items() if k != "methods"},
            "evaluation": cfg["evaluation"], "data": cfg["data"], "checkpoint": checkpoint}


def run_method(cfg, dataset, model_name, seed, method, path):
    settings = _settings(cfg, dataset, model_name, seed)
    if path.exists() and json.loads(path.read_text())["settings"] == settings:
        return

    device = get_device(cfg)
    data = load_dataset(cfg, dataset, seed)
    model = load_trained(cfg, dataset, model_name, seed, data)
    background = data["train"][0]
    x_test, y_test = data["test"]
    count = len(x_test) if cfg["data"]["max_test_instances"] is None \
        else min(len(x_test), cfg["data"]["max_test_instances"])

    instances = []
    start = time.time()
    for i in range(count):
        x, label = x_test[i], int(y_test[i])
        # Seeded per instance: every method sees exactly the same noisy series.
        noise = np.random.default_rng([seed, i, 0]).normal(0, cfg["evaluation"]["noise_std"], len(x))
        rng = np.random.default_rng([seed, i, 1])
        clean = explain(method, x, label, model, background, cfg, rng, device)
        noisy = explain(method, (x + noise).astype(np.float32), label, model, background, cfg, rng, device)
        instances.append({
            "index": i,
            "label": label,
            "bounds": [int(b) for b in clean.bounds],
            "scores": [float(s) for s in clean.scores],
            "faithfulness": faithfulness(model, x, clean, label, device),
            "robustness": rank_match(clean, noisy),
            "all_zero": bool(np.allclose(clean.scores, 0)),
        })

    seconds = time.time() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dataset": dataset, "model": model_name, "seed": seed, "method": method,
                                "seconds": seconds, "settings": settings, "instances": instances}))
    mean = lambda key: np.mean([r[key] for r in instances])
    print(f"{dataset} {model_name} seed={seed} {method:14s} faith={mean('faithfulness'):.3f} "
          f"robust={mean('robustness'):.3f} ({seconds:.0f}s)", flush=True)


def _grid(cfg):
    for dataset in cfg["data"]["datasets"]:
        for model_name in cfg["models"]:
            for seed in cfg["experiment"]["seeds"]:
                yield dataset, model_name, seed


def evaluate_all(cfg):
    for dataset, model_name, seed in _grid(cfg):
        for method in cfg["explain"]["methods"]:
            path = output_dir(cfg) / "explanations" / f"{dataset}_{model_name}_seed{seed}_{method}.json"
            run_method(cfg, dataset, model_name, seed, method, path)


def sweep_ns(cfg):
    """InteDisUX with different initial segment counts (paper Fig. 7)."""
    for ns in cfg["sweep"]["ns_values"]:
        variant = copy.deepcopy(cfg)
        variant["explain"]["intedisux"]["ns"] = ns
        for dataset, model_name, seed in _grid(cfg):
            path = output_dir(cfg) / "sweep" / f"{dataset}_{model_name}_seed{seed}_ns{ns}.json"
            run_method(variant, dataset, model_name, seed, "intedisux", path)
