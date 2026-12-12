"""
Report figures and a markdown copy of the main tables (Team 8). Reads only the saved data, labels and
results/tables (written by evaluate.py); every number in a figure comes from those files.

  fig1_data            where the messages come from (per set) and how often each signal is labeled
  fig2_training        training vs held-out loss: LoRA per epoch, LR per signal
  fig3_test            macro F1 with 95% intervals on test2 (unseen) and test250
  fig4_label_ablation  keyword vs app training labels, same model and setup (test2)
  fig5_per_signal      F1 per signal and method (test2 and test250)
  fig6_false_alarms    share of normal messages flagged, with the 2% cap
  fig7_probes          probe-only signals on the 50 synthetic probes (prompted methods)
  fig8_cost            quality vs scoring time per message
Writes report/figures/*.png and tables.md (for another results folder, e.g. a rerun: <results>/figures/).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import experiment  # noqa: E402
from common import LABELS, POOL_APP, PROBE, SHORT, SPLITS, TRAINED, load_set  # noqa: E402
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


def interval_plot(ax, d, color, fmt="{:.2f}"):
    """Dots with 95% interval whiskers, one row per method, best at the top."""
    d = d.sort_values("estimate")
    y = np.arange(len(d))
    ax.hlines(y, d.ci_low, d.ci_high, color=color, lw=2)
    ax.plot(d.estimate, y, "o", ms=6, color=color, mec="white", mew=1.5)
    pad = 0.015 * (np.nanmax(d.ci_high.fillna(d.estimate)) - min(0, np.nanmin(d.ci_low.fillna(d.estimate))))
    for yi, (_, r) in zip(y, d.iterrows()):
        right = r.ci_high if pd.notna(r.ci_high) else r.estimate
        ax.text(right + pad, yi, fmt.format(r.estimate), va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [label(k) for k in d.method])
    ax.grid(axis="y", visible=False)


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


def fig_test(metrics):
    sets = [("test2", "Test 2 (unseen; URG, AUTH, INFO)"), ("test250", "Test 250 (round 2 methods: already seen)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, (s, title) in zip(axes, sets):
        d = metrics[(metrics.set == s) & (metrics.metric == "macro_f1")]
        interval_plot(ax, d, SERIES[0])
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("macro F1 at the frozen thresholds\n(95% group-bootstrap interval)")
        ax.set_title(title)
    fig.tight_layout()
    save(fig, "fig3_test")


def fig_label_ablation(metrics):
    pairs = [("lr_keyword", "lr_app"), ("lora15_keyword", "lora15_app"), ("lora7_keyword", "lora7_app")]
    d = metrics[(metrics.set == "test2") & (metrics.metric == "macro_f1")].set_index("method")
    pairs = [p for p in pairs if all(k in d.index for k in p)]
    if not pairs:
        return
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for y, (kw, app) in enumerate(pairs):
        for k, c, name, dy in [(kw, SERIES[1], "keyword-rule labels", -0.14), (app, SERIES[0], "app labels", 0.14)]:
            ax.hlines(y + dy, d.ci_low[k], d.ci_high[k], color=c, lw=2)
            ax.plot(d.estimate[k], y + dy, "o", ms=7, color=c, mec="white", mew=1.5, label=name if y == 0 else None)
            ax.text(d.ci_high[k] + 0.004, y + dy, f"{d.estimate[k]:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(pairs)), [label(app).replace(", app labels", "") for _, app in pairs])
    ax.set_ylim(-0.6, len(pairs) - 0.3)
    ax.set_xlabel("Test 2 macro F1 (95% interval)")
    ax.set_title("Same model and setup, trained on keyword-rule vs app labels")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "fig4_label_ablation")


def fig_per_signal(per):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [4, 5]})
    for ax, s in zip(axes, ["test2", "test250"]):
        d = per[per.set == s].pivot_table(index="method", columns="signal", values="f1", sort=False)
        d = d[[c for c in TRAINED if c in d.columns]]
        ax.imshow(d.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(d.values):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else INK)
        ax.set_xticks(range(d.shape[1]), [SHORT[c] for c in d.columns])
        ax.set_yticks(range(len(d)), [label(k) for k in d.index] if s == "test2" else [""] * len(d))
        ax.grid(False)
        ax.set_title(f"F1 per signal, {'Test 2' if s == 'test2' else 'Test 250'}")
    fig.tight_layout()
    save(fig, "fig5_per_signal")


def fig_false_alarms(fa):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for ax, s in zip(axes, ["normal_test", "normal_test2"]):
        d = fa[fa.set == s].rename(columns={"rate": "estimate"})
        interval_plot(ax, d, SERIES[1], fmt="{:.1%}")
        ax.axvline(0.02, color=INK2, ls="--", lw=1)
        ax.text(0.0203, len(d) - 0.6, "2% cap", fontsize=8, color=INK2)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
        ax.set_xlabel("share of 1,000 normal messages flagged (95% interval)")
        ax.set_title(f"False alarms, {s.replace('_', ' ')}")
    fig.tight_layout()
    save(fig, "fig6_false_alarms")


def fig_probes(pr):
    if pr.empty:
        return
    keys = list(dict.fromkeys(pr.method))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x, w = np.arange(len(PROBE)), 0.8 / len(keys)
    for i, k in enumerate(keys):
        d = pr[pr.method == k].set_index("signal").loc[PROBE]
        off = (i - (len(keys) - 1) / 2) * w
        ax.bar(x + off, d.f1, w, color=SERIES[i % len(SERIES)], edgecolor="white", lw=1, label=label(k))
        ax.errorbar(x + off, d.f1, yerr=[d.f1 - d.f1_ci_low, d.f1_ci_high - d.f1], fmt="none", ecolor=INK2, lw=1)
    ax.set_xticks(x, [SHORT[s] for s in PROBE])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 on the 50 probes (95% interval)")
    ax.set_title("Probe-only signals (no training labels; synthetic probes)")
    ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1, 1))
    ax.grid(axis="x", visible=False)
    save(fig, "fig7_probes")


def fig_cost(metrics, cost):
    d = metrics[(metrics.set == "test2") & (metrics.metric == "macro_f1")].merge(cost, on="method")
    d = d.dropna(subset=["ms_per_message_test2"])
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(d.ms_per_message_test2, d.estimate, s=40, color=SERIES[0], edgecolor="white", lw=1.5, zorder=3)
    placed = []  # (log10 x, label y) of labels already drawn
    for _, r in d.sort_values("estimate", ascending=False).iterrows():
        lx, ty = np.log10(r.ms_per_message_test2), r.estimate
        while any(abs(lx - px) < 0.9 and abs(ty - py) < 0.025 for px, py in placed):
            ty -= 0.028
        placed.append((lx, ty))
        ax.annotate(label(r.method), (r.ms_per_message_test2, r.estimate), xytext=(r.ms_per_message_test2 * 1.15, ty),
                    textcoords="data", va="center", fontsize=7, color=INK2,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.5} if ty != r.estimate else None)
    ax.set_xscale("log")
    ax.set_xlabel("scoring time, ms per message (log scale; LR on CPU, Qwen methods on the GPU)")
    ax.set_ylabel("Test 2 macro F1")
    ax.set_title("Quality vs cost")
    save(fig, "fig8_cost")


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
        metrics = pd.read_csv(tables / "metrics.csv")
        fig_test(metrics)
        fig_label_ablation(metrics)
        fig_per_signal(pd.read_csv(tables / "per_signal.csv"))
        fig_false_alarms(pd.read_csv(tables / "false_alarms.csv"))
        fig_probes(pd.read_csv(tables / "probes.csv"))
        fig_cost(metrics, pd.read_csv(tables / "cost.csv"))
        tables_md(tables)
    print(f"figures -> {OUT}")


if __name__ == "__main__":
    main()
