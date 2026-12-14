"""
The two report figures and a markdown copy of the main tables (Team 8). Reads only the saved data, labels and
results/tables (written by evaluate.py); every number in a figure comes from those files.

  fig1_data            where the messages come from (per set) and how often each signal is labeled
  fig2_training        training vs held-out loss: LoRA per epoch, LR per signal
Writes report/figures/*.png and tables.md (for another results folder, e.g. a rerun: <results>/figures/).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import experiment  # noqa: E402
from common import LABELS, POOL_APP, SHORT, SPLITS, TRAINED, load_set  # noqa: E402
from experiment import METHODS  # noqa: E402

REPORT = Path("report/figures")  # figures of the committed results; another results folder gets <results>/figures
OUT = REPORT
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # categorical, fixed order (validated, light)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
SOURCES = ["phishing", "spam", "legit_email", "ham", "chat"]


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
        "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def label(key):
    return METHODS[key]["label"] if key in METHODS else key


# ---------------------------------------------------------------- figures

def fig_data():
    sets = {"Pool train + val": load_set("trainval"), "Test 250": load_set("test250"), "Test 2": load_set("test2"),
            "Normal val": load_set("normal_val"), "Normal test": load_set("normal_test"),
            "Normal test 2": load_set("normal_test2")}
    mix = pd.DataFrame({k: v.source_label.value_counts() for k, v in sets.items()}).reindex(SOURCES).fillna(0).T
    pool = pd.read_csv(SPLITS / "pool.csv")
    tv = pool[pool.split.isin(["train", "val"])]
    app = pd.read_csv(POOL_APP)
    freq = pd.DataFrame({
        "Pool train + val, keyword rules": tv[TRAINED].mean(),
        "Pool train + val, apps": (app[TRAINED] == 1).sum() / app[TRAINED].notna().sum(),
        "Test 250 (final)": pd.read_csv(LABELS / "test250_final.csv")[TRAINED].mean(),
        "Test 2 (final)": pd.read_csv(LABELS / "test2_final.csv")[TRAINED].mean()})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.1]})
    share = mix.div(mix.sum(axis=1), axis=0)
    left = np.zeros(len(share))
    for i, s in enumerate(SOURCES):
        a.barh(range(len(share)), share[s], left=left, color=SERIES[i], height=0.6, edgecolor="white", lw=2, label=s)
        left += share[s].values
    a.set_yticks(range(len(share)), [f"{k} (n={int(mix.loc[k].sum()):,})" for k in share.index])
    a.invert_yaxis()
    a.set_xlim(0, 1)
    a.set_xlabel("share of messages")
    a.set_title("Where the messages come from")
    a.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=8)
    a.grid(axis="y", visible=False)
    x, w = np.arange(len(TRAINED)), 0.2
    for i, c in enumerate(freq.columns):
        b.bar(x + (i - 1.5) * w, freq[c], w, color=SERIES[i], edgecolor="white", lw=1, label=c)
    b.set_xticks(x, [SHORT[s] for s in TRAINED])
    b.set_ylabel("share of labeled messages with the signal")
    b.set_title("How often each signal is labeled")
    b.legend(fontsize=8)
    b.grid(axis="x", visible=False)
    save(fig, "fig1_data")


def fig_training(results):
    folder = {k: results / c.get("folder", k) for k, c in METHODS.items()}
    loras = [k for k, c in METHODS.items() if c["kind"] == "lora" and (folder[k] / "fold0" / "train_log.json").exists()]
    lrs = [k for k, c in METHODS.items() if c["kind"] == "lr" and (folder[k] / "lr_log.json").exists()]
    if not loras and not lrs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for i, k in enumerate(loras):
        hist = pd.concat([pd.DataFrame(json.loads(p.read_text())["history"])
                          for p in sorted(folder[k].glob("fold*/train_log.json"))])
        h = hist.groupby("epoch")[["train_loss", "heldout_loss"]].mean()
        c = SERIES[i % len(SERIES)]
        axes[0].plot(h.index, h.train_loss, "--", color=c, lw=2)
        axes[0].plot(h.index, h.heldout_loss, "-", color=c, lw=2, marker="o", ms=4, label=label(k))
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("BCE loss (mean over folds)")
    axes[0].set_title("LoRA: training (dashed) vs held-out (solid) loss")
    axes[0].legend(fontsize=7)
    x, w = np.arange(len(TRAINED)), 0.8 / max(len(lrs), 1)
    for i, k in enumerate(lrs):
        ls = json.loads((folder[k] / "lr_log.json").read_text())["losses"]
        off = (i - (len(lrs) - 1) / 2) * w
        axes[1].bar(x + off, [ls[s]["heldout_log_loss"] for s in TRAINED], w, color=SERIES[i], edgecolor="white",
                    label=f"{label(k)}, held-out")
        axes[1].plot(x + off, [ls[s]["train_log_loss"] for s in TRAINED], "_", ms=14, mew=2, color=INK)
    axes[1].set_xticks(x, [SHORT[s] for s in TRAINED])
    axes[1].set_ylabel("log loss")
    axes[1].set_title("LR: training (black tick) vs held-out (bar) log loss")
    axes[1].legend(fontsize=7)
    axes[1].grid(axis="x", visible=False)
    fig.text(0, -0.04, "Training loss is against each method's own training labels; held-out loss against the app "
             "labels (round 1: pool val; round 2: out-of-fold over pool train + val).", fontsize=7, color=MUTED)
    save(fig, "fig2_training")


def markdown(df: pd.DataFrame) -> str:
    rows = [list(map(str, df.columns))] + df.astype(str).values.tolist()
    return "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(r) + " |" for r in rows[1:]])


def tables_md(tables: Path):
    parts = ["# Results tables\n", "Generated by `src/figures.py` from `results/tables/`. Intervals: 95%, group "
             "bootstrap.\n"]
    for name, title in [("summary", "Headline numbers per method"), ("pairs", "Paired differences"),
                        ("validation", "What tuning chose"), ("probes", "Probes"), ("cost", "Cost")]:
        p = tables / f"{name}.csv"
        if p.exists():
            parts += [f"\n## {title}\n", markdown(pd.read_csv(p).fillna("")), ""]
    (OUT / "tables.md").write_text("\n".join(parts), encoding="utf-8")


def main(results=experiment.RESULTS):
    global OUT
    results = Path(results)
    OUT = REPORT if results.resolve() == Path("results").resolve() else results / "figures"
    style()
    tables = results / "tables"
    fig_data()
    fig_training(results)
    if (tables / "metrics.csv").exists():
        tables_md(tables)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
