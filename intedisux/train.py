"""Train the classifiers with early stopping on the validation loss."""
import copy
import json

import torch
from torch import nn

from .config import get_device, output_dir, set_seed
from .data import load_dataset
from .models import build_model, predict_proba


def checkpoint_path(cfg, dataset, model_name, seed):
    return output_dir(cfg) / "checkpoints" / f"{dataset}_{model_name}_seed{seed}.pt"


def train_one(cfg, dataset, model_name, seed):
    set_seed(seed)
    device = get_device(cfg)
    data = load_dataset(cfg, dataset, seed)
    params = cfg["train"]

    model = build_model(cfg, model_name, data["length"], data["n_classes"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    loss_fn = nn.CrossEntropyLoss()
    x_train, y_train = (torch.as_tensor(a).to(device) for a in data["train"])
    x_val, y_val = (torch.as_tensor(a).to(device) for a in data["val"])

    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(params["max_epochs"]):
        model.train()
        order = torch.randperm(len(x_train), device=device)
        for batch in order.split(params["batch_size"]):
            if len(batch) < 2:  # BatchNorm cannot train on a single sample
                continue
            optimizer.zero_grad()
            loss_fn(model(x_train[batch]), y_train[batch]).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        if val_loss < best_loss:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= params["patience"]:
            break

    model.load_state_dict(best_state)
    result = {"dataset": dataset, "model": model_name, "seed": seed,
              "best_epoch": best_epoch, "val_loss": best_loss}
    for split in ("train", "val", "test"):
        x, y = data[split]
        result[f"{split}_accuracy"] = float((predict_proba(model, x, device).argmax(1) == y).mean())

    path = checkpoint_path(cfg, dataset, model_name, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_trained(cfg, dataset, model_name, seed, data):
    device = get_device(cfg)
    model = build_model(cfg, model_name, data["length"], data["n_classes"]).to(device)
    state = torch.load(checkpoint_path(cfg, dataset, model_name, seed), map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def train_all(cfg):
    for dataset in cfg["data"]["datasets"]:
        for model_name in cfg["models"]:
            for seed in cfg["experiment"]["seeds"]:
                r = train_one(cfg, dataset, model_name, seed)
                print(f"{dataset} {model_name} seed={seed}: test acc {r['test_accuracy']:.3f} "
                      f"(best epoch {r['best_epoch']})")
