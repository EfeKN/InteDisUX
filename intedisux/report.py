"""Build numbered tables (Markdown) and figures (PNG) from the stored results."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA

from .config import PROJECT_ROOT, get_device, output_dir
from .data import load_dataset
from .explain.lime import _apply_masks, _draw_masks, limesegment_bounds, realistic_background
from .models import predict_proba
from .train import checkpoint_path, load_trained

NAMES = {"neves": "N (Neves et al.)", "guilleme": "G (Guilleme et al.)", "limesegment": "LIMESegment",
         "sigsegment": "SIGSegment", "dissigsegment": "DisSIGSegment", "intedisux": "InteDisUX",
         "cnn": "CNN", "lstmfcn": "LSTM-FCN"}
PAPER_METHODS = ["neves", "guilleme", "limesegment", "intedisux"]
ABLATION = ["limesegment", "sigsegment", "dissigsegment", "intedisux"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # fixed categorical order
INK, GRID = "#191919", "#dddddd"


def _load_results(folder):
    rows = []
    for path in sorted(folder.glob("*.json")):
        result = json.loads(path.read_text())
        for instance in result["instances"]:
            rows.append({**{k: result[k] for k in ("dataset", "model", "seed", "method")},
                         "ns": result["settings"]["explain"]["intedisux"]["ns"],
                         "seconds": result["seconds"] / len(result["instances"]),
                         "n_segments": len(instance["scores"]),
                         **{k: instance[k] for k in ("faithfulness", "robustness", "all_zero")}})
    return pd.DataFrame(rows)


def _per_model(results):
    """Average over instances first, then over seeds."""
    keys = ["faithfulness", "robustness", "all_zero", "n_segments", "seconds"]
    per_seed = results.groupby(["dataset", "model", "method", "seed"])[keys].mean()
    return per_seed.groupby(["dataset", "model", "method"]).mean()


def _pm(values):
    """mean +- std across classifiers, as in Table 1 of the paper."""
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


def _markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def make_tables(cfg, results):
    out = output_dir(cfg)
    paper = yaml.safe_load((PROJECT_ROOT / "configs" / "paper_results.yaml").read_text(encoding="utf-8"))
    per_model = _per_model(results)
    text = []

    rows = []
    for dataset in cfg["data"]["datasets"]:
        for model in cfg["models"]:
            acc = [json.loads(checkpoint_path(cfg, dataset, model, s).with_suffix(".json").read_text())
                   ["test_accuracy"] for s in cfg["experiment"]["seeds"]]
            rows.append([dataset, NAMES[model], f"{np.mean(acc):.3f} ± {np.std(acc):.3f}"])
    text.append("**Table 3.** Test accuracy of the classifiers (mean ± std over seeds).\n\n"
                + _markdown(["Dataset", "Model", "Accuracy"], rows))

    models = cfg["models"]
    model_names = [NAMES[m] for m in models]

    def score_rows(methods, metric, paper_column):
        """One row per dataset and method: each classifier, their mean, and the paper value."""
        rows = []
        for dataset in cfg["data"]["datasets"]:
            for method in methods:
                values = per_model.loc[(dataset, slice(None), method), metric]
                row = [dataset, NAMES[method]]
                row += [f"{per_model.loc[(dataset, m, method), metric]:.3f}" for m in models]
                row.append(_pm(values))
                if paper_column is not None:
                    ref = paper.get(dataset, {}).get(method)
                    row.append(f"{ref[paper_column]:.3f} ± {ref[paper_column + 1]:.3f}" if ref else "–")
                rows.append(row)
        return rows

    # Tables 4 and 5: the four methods of Table 1 in the paper.
    main = [m for m in PAPER_METHODS if m in cfg["explain"]["methods"]]
    header = ["Dataset", "Method", *model_names, "Mean ± std", "Paper (5 classifiers)"]
    for number, metric, column in [(4, "faithfulness", 0), (5, "robustness", 2)]:
        text.append(f"**Table {number}.** {metric.capitalize()} (higher is better), per classifier and averaged, "
                    "next to Table 1 of the paper.\n\n" + _markdown(header, score_rows(main, metric, column)))

    rows = []
    for dataset in cfg["data"]["datasets"]:
        for model in models:
            for method in main:
                v = per_model.loc[(dataset, model, method)]
                rows.append([dataset, NAMES[model], NAMES[method], f"{100 * v.all_zero:.1f}",
                             f"{v.n_segments:.2f}", f"{v.seconds:.3f}"])
    text.append("**Table 6.** Diagnostics of the explanations (mean over seeds).\n\n"
                + _markdown(["Dataset", "Model", "Method", "All-zero scores (%)", "Segments",
                             "Seconds per instance"], rows))

    (out / "tables.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, cfg, name):
    folder = PROJECT_ROOT / cfg["experiment"]["figures_dir"]
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_ablation(cfg, results):
    per_model = _per_model(results)
    datasets = cfg["data"]["datasets"]
    methods = [m for m in ABLATION if m in cfg["explain"]["methods"]]
    fig, axes = plt.subplots(2, 1, figsize=(max(6, 1.6 * len(datasets)), 6.5), sharex=True)
    width = 0.8 / len(methods)
    for ax, metric in zip(axes, ["faithfulness", "robustness"]):
        for i, method in enumerate(methods):
            values = [per_model.loc[(d, slice(None), method), metric] for d in datasets]
            x = np.arange(len(datasets)) + (i - (len(methods) - 1) / 2) * width
            means = [v.mean() for v in values]
            bars = ax.bar(x, means, width * 0.92, yerr=[v.std(ddof=0) for v in values], color=COLORS[i],
                          label=NAMES[method], error_kw={"elinewidth": 1, "ecolor": INK, "capsize": 2})
            ax.bar_label(bars, fmt="%.2f", fontsize=8, color=INK)
        ax.set_ylabel(metric.capitalize())
        ax.margins(y=0.15)
        _style(ax)
    axes[1].set_xticks(np.arange(len(datasets)), datasets)
    axes[0].legend(frameon=False, ncol=len(methods), loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=8)
    _save(fig, cfg, "figure4_ablation.png")


def figure_segment_counts(cfg, results):
    ours = results[results.method == "intedisux"]
    models = cfg["models"]
    fig, axes = plt.subplots(len(cfg["data"]["datasets"]), len(models), squeeze=False, sharey=True,
                             figsize=(3.5 * len(models), 2.8 * len(cfg["data"]["datasets"])))
    ns = cfg["explain"]["intedisux"]["ns"]
    for row, dataset in zip(axes, cfg["data"]["datasets"]):
        for ax, model in zip(row, models):
            counts = ours[(ours.dataset == dataset) & (ours.model == model)].n_segments
            ax.hist(counts, bins=np.arange(1.5, ns + 1.5), color=COLORS[0], rwidth=0.9)
            ax.set_title(f"{dataset} / {NAMES[model]}", fontsize=10)
            ax.set_xlabel("Final number of segments")
            _style(ax)
        row[0].set_ylabel("Instances (all seeds)")
    fig.tight_layout()
    _save(fig, cfg, "figure5_segment_counts.png")


def figure_ns_sweep(cfg):
    folder = output_dir(cfg) / "sweep"
    results = _load_results(folder) if folder.exists() else pd.DataFrame()
    if results.empty:
        return
    results = results[results.ns.isin(cfg["sweep"]["ns_values"])]
    keys = ["faithfulness", "robustness"]
    per_model = results.groupby(["dataset", "ns", "model", "seed"])[keys].mean() \
        .groupby(["dataset", "ns", "model"]).mean()
    for dataset in cfg["data"]["datasets"]:
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
        grouped = per_model.loc[dataset].groupby("ns")
        mean, std = grouped.mean(), grouped.std(ddof=0)
        for ax, metric, color in zip(axes, keys, COLORS):
            ax.errorbar(mean.index, mean[metric], yerr=std[metric], color=color, linewidth=2,
                        marker="o", markersize=6, capsize=2)
            ax.set_title(f"{dataset}: {metric}", fontsize=10)
            ax.set_xlabel("Initial number of segments $N_s$")
            ax.set_ylim(bottom=0)
            _style(ax)
        fig.tight_layout()
        _save(fig, cfg, f"figure6_ns_sweep_{dataset}.png")


def figure_examples(cfg):
    """One correctly classified test series per class with its InteDisUX segments and scores."""
    model_name, seed = cfg["models"][0], cfg["experiment"]["seeds"][0]
    for dataset in cfg["data"]["datasets"]:
        path = output_dir(cfg) / "explanations" / f"{dataset}_{model_name}_seed{seed}_intedisux.json"
        if not path.exists():
            continue
        instances = json.loads(path.read_text())["instances"]
        data = load_dataset(cfg, dataset, seed)
        x_test = data["test"][0]
        model = load_trained(cfg, dataset, model_name, seed, data)
        predicted = predict_proba(model, x_test, get_device(cfg)).argmax(axis=1)
        chosen = {}
        for r in instances:
            if predicted[r["index"]] == r["label"]:
                chosen.setdefault(r["label"], r)
        if not chosen:
            continue
        fig, axes = plt.subplots(len(chosen), 1, figsize=(7.5, 2.4 * len(chosen)), squeeze=False)
        for ax, (label, r) in zip(axes[:, 0], sorted(chosen.items())):
            largest = max(np.abs(r["scores"]).max(), 1e-12)
            for a, b, score in zip(r["bounds"][:-1], r["bounds"][1:], r["scores"]):
                color = "#257de0" if score >= 0 else "#ec4647"
                ax.axvspan(a, b, color=color, alpha=0.08 + 0.3 * abs(score) / largest, linewidth=0)
                ax.axvline(a, color="white", linewidth=2)
                ax.text((a + b) / 2, 1.02, f"{score:+.2f}", ha="center", fontsize=8, color=INK,
                        transform=ax.get_xaxis_transform())
            ax.plot(x_test[r["index"]], color=INK, linewidth=1.5)
            ax.set_xlim(0, len(x_test[0]))
            ax.set_title(f"{dataset} / {NAMES[model_name]}, class index {label}, test instance {r['index']}",
                         fontsize=10, pad=16)
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        _save(fig, cfg, f"figure7_examples_{dataset}.png")


def figure_lime_samples(cfg):
    """PCA view of one instance and its LIMESegment perturbation samples (paper Fig. 5)."""
    model_name, seed = cfg["models"][0], cfg["experiment"]["seeds"][0]
    params = cfg["explain"]["limesegment"]
    device = get_device(cfg)
    for dataset in cfg["data"]["datasets"]:
        data = load_dataset(cfg, dataset, seed)
        model = load_trained(cfg, dataset, model_name, seed, data)
        x_test, y_test = data["test"]
        x = x_test[0]
        bounds = limesegment_bounds(x, params)
        masks = _draw_masks(params["n_samples"], len(bounds) - 1, np.random.default_rng(seed))
        flat = realistic_background(x, params["stft_nperseg"])
        samples = _apply_masks(x, bounds, masks, lambda k, a, b: flat[a:b])
        sample_class = predict_proba(model, samples, device).argmax(axis=1)

        pca = PCA(n_components=2).fit(x_test)
        test_2d, samples_2d = pca.transform(x_test), pca.transform(samples)
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for label, marker in zip(np.unique(y_test), ["o", "x"]):
            points = test_2d[y_test == label]
            ax.scatter(*points.T, marker=marker, s=18, color=COLORS[label], alpha=0.5,
                       label=f"class {label} test")
        for label in np.unique(sample_class):
            points = samples_2d[sample_class == label]
            ax.scatter(*points.T, marker="s", s=70, facecolor="none", edgecolor=COLORS[label], linewidth=2,
                       label=f"sample predicted {label} (n={len(points)})")
        ax.scatter(*pca.transform(x[None]).T, marker="*", s=220, color=INK, label="explained instance")
        distinct = len(np.unique(samples, axis=0))
        ax.set_title(f"{dataset} / {NAMES[model_name]}: {distinct} distinct samples of {len(samples)}", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
        ax.spines[["top", "right"]].set_visible(False)
        _save(fig, cfg, f"figure8_lime_samples_{dataset}.png")


def make_report(cfg):
    results = _load_results(output_dir(cfg) / "explanations")
    make_tables(cfg, results)
    if cfg["experiment"]["make_figures"]:
        figure_ablation(cfg, results)
        figure_segment_counts(cfg, results)
        figure_ns_sweep(cfg)
        figure_examples(cfg)
        figure_lime_samples(cfg)
    print(f"Report written to {output_dir(cfg)}")
