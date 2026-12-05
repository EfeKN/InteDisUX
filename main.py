"""Entry point:  python main.py --config configs/ecg200.yaml --step all"""
import argparse

import yaml

from intedisux.config import load_config, output_dir
from intedisux.data import download_dataset
from intedisux.evaluate import evaluate_all, sweep_ns
from intedisux.report import make_report
from intedisux.train import train_all


def download_all(cfg):
    for name in cfg["data"]["datasets"]:
        download_dataset(cfg, name)


STEPS = {"download": download_all, "train": train_all, "explain": evaluate_all,
         "sweep": sweep_ns, "report": make_report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ecg200.yaml")
    parser.add_argument("--step", choices=["all", *STEPS], default="all")
    args = parser.parse_args()

    cfg = load_config(args.config)
    # Keep a copy of the exact settings next to the results.
    (output_dir(cfg) / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    for name, step in STEPS.items():
        if args.step in ("all", name):
            print(f"=== {name} ===", flush=True)
            step(cfg)


if __name__ == "__main__":
    main()
