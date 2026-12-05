"""Download and load univariate UCR datasets."""
import urllib.request
import zipfile

import numpy as np
from sklearn.model_selection import train_test_split

from .config import PROJECT_ROOT


def download_dataset(cfg, name):
    """Fetch <name>.zip and extract only the two .txt files we need."""
    folder = PROJECT_ROOT / cfg["data"]["root"] / name
    wanted = [f"{name}_TRAIN.txt", f"{name}_TEST.txt"]
    if all((folder / w).exists() for w in wanted):
        print(f"{name}: already downloaded")
        return
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{name}.zip"
    if not archive.exists():
        url = cfg["data"]["url_template"].format(name=name)
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as z:
        for w in wanted:
            # Write to a fixed file name, so paths inside the archive are never trusted.
            (folder / w).write_bytes(z.read(w))


def _fill_missing(series):
    """Linear interpolation of NaN values (needed e.g. for DodgerLoopGame)."""
    nan = np.isnan(series)
    if nan.any():
        t = np.arange(len(series))
        series[nan] = np.interp(t[nan], t[~nan], series[~nan])
    return series


def _read_split(path, z_normalize):
    table = np.loadtxt(path)
    labels, x = table[:, 0], table[:, 1:]
    x = np.stack([_fill_missing(row) for row in x])
    if z_normalize:
        x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)
    return x.astype(np.float32), labels


def load_dataset(cfg, name, seed):
    """Return train/val/test arrays. The test set is never used for model selection."""
    folder = PROJECT_ROOT / cfg["data"]["root"] / name
    x_train, y_train = _read_split(folder / f"{name}_TRAIN.txt", cfg["data"]["z_normalize"])
    x_test, y_test = _read_split(folder / f"{name}_TEST.txt", cfg["data"]["z_normalize"])

    # Map the original labels (ECG200 uses -1 / 1) to 0..K-1.
    classes = np.unique(y_train)
    y_train = np.searchsorted(classes, y_train)
    y_test = np.searchsorted(classes, y_test)

    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=cfg["data"]["val_fraction"], stratify=y_train, random_state=seed
    )
    return {
        "train": (x_tr, y_tr),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
        "n_classes": len(classes),
        "length": x_train.shape[1],
    }
