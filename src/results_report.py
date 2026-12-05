"""
Results figures for the report and the final presentation (Team 8 · Avi Kodali and Vatsal Malkari).
Everything is read from committed result files (scores at the frozen thresholds, training logs, bootstrap
intervals); nothing is tuned or rescored. Rules/LR predictions for the PR curves are rebuilt with the frozen
model, as in bootstrap_ci.py (which checks they match the committed tables).

Writes to report/results/:
  figs/figR1_lora_training.png    LoRA per epoch: train vs val loss, val macro AP, kept epoch
  figs/figR2_lr_training.png      LR: train vs val log loss per signal; C search (val macro AP per C)
  figs/figR3_test250_macro.png    test250 macro F1 and macro AP with 95% bootstrap intervals, all methods
  figs/figR4_test250_signals.png  test250 F1 per signal with 95% intervals
  figs/figR5_pr_curves.png        test250 precision-recall curves per signal, with each method's frozen operating point
  figs/figR6_false_alarms.png     normal_test: share of normal messages flagged, with intervals and the 2% cap
  figs/figR7_cost.png             macro F1 vs scoring time per message (log scale)
  figs/figR8_probes.png           probe-only signals on the 50 synthetic probes: zero-shot vs few-shot F1
  tables.md                       the numbers behind every figure

Usage (from the project folder, with PYTHONPATH=src; needs results/lr_model.joblib from train_lr.py
and results/bootstrap/ from bootstrap_ci.py):
    python src/results_report.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from bootstrap_ci import SHORT as SIGKEY
from bootstrap_ci import lr_model, predictions, qwen_predictions
from data_report import INK, INK2, MUTED, SERIES, SHORT, style
from keyword_rules import SIGNALS
from qwen_prompt import load_set

OUT = Path("report/results")
FIGS = OUT / "figs"
BOOT = Path("results/bootstrap")
METHODS = ["keyword rules", "logistic regression", "zero-shot", "few-shot", "LoRA"]
LABEL = {"keyword rules": "Keyword rules", "logistic regression": "Logistic regression", "zero-shot": "Zero-shot",
         "few-shot": "Few-shot", "LoRA": "LoRA"}
COLOR = dict(zip(METHODS, SERIES))  # fixed order, same in every figure
TRAIN_GRAY = MUTED  # training curves and bars


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGS / name)


def note(fig, text, y=-0.02):
    fig.text(0.01, y, text, ha="left", va="top", fontsize=8.5, color=INK2, wrap=True)


def md(df, index=True):
    d = df.reset_index() if index else df
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- training curves
def fig_lora_training():
    log = json.loads(Path("results/lora/train_log.json").read_text())
    h = pd.DataFrame(log["history"])
    best = log["best_epoch"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.4))
    a.plot(h.epoch, h.train_loss, color=TRAIN_GRAY, lw=2, marker="o", ms=5, label="training loss (keyword labels)")
    a.plot(h.epoch, h.val_loss, color=COLOR["LoRA"], lw=2, marker="o", ms=5, label="validation loss (app labels)")
    a.set_xlabel("epoch")
    a.set_ylabel("BCE loss")
    a.set_ylim(0, max(h.train_loss.max(), h.val_loss.max()) * 1.12)
    a.set_title("Loss per epoch")
    last = h.iloc[-1]
    a.text(last.epoch, last.val_loss + 0.03, f"{last.val_loss:.2f}", ha="center", fontsize=8.5, color=INK2)
    a.text(last.epoch, last.train_loss + 0.03, f"{last.train_loss:.4f}", ha="center", fontsize=8.5, color=INK2)
    a.legend(loc="center right")
    b.plot(h.epoch, h.val_macro_ap, color=COLOR["LoRA"], lw=2, marker="o", ms=5)
    kb = h[h.epoch == best].iloc[0]
    b.scatter([best], [kb.val_macro_ap], s=110, facecolor="none", edgecolor=INK, lw=1.5, zorder=5)
    b.annotate(f"kept: epoch {best}\nmacro AP {kb.val_macro_ap:.3f}", (best, kb.val_macro_ap), xytext=(18, -4),
               textcoords="offset points", fontsize=8.5, color=INK2, va="center")
    b.set_ylim(0.78, 0.88)
    b.set_xlabel("epoch")
    b.set_ylabel("macro average precision")
    b.set_title("Validation macro AP (app labels)")
    for ax in (a, b):
        ax.set_xticks(h.epoch)
    fig.suptitle("LoRA fine-tuning of Qwen2.5-1.5B-Instruct (8 epochs, 1,599 training messages)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", y=1.04)
    note(fig, "Training loss is against the keyword-rule labels the model trains on; validation loss and AP are "
              "against the app consensus labels on the 200 pool validation messages. The model fits the keyword labels "
              "almost perfectly while validation loss rises after epoch 1: part overfitting, part the two label sets "
              "disagreeing.")
    fig.tight_layout()
    save(fig, "figR1_lora_training.png")
    return h, best


def fig_lr_training():
    r = json.loads(Path("results/lr_results.json").read_text())
    L = pd.DataFrame(r["losses"]).T.loc[SIGNALS]
    cs = {float(k): v for k, v in r["c_search_val_mean_pr_auc"].items()}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(SIGNALS))
    w = 0.36
    a.bar(x - w / 2 - 0.01, L.train_log_loss, w, color=TRAIN_GRAY, label="training (keyword labels)")
    a.bar(x + w / 2 + 0.01, L.val_log_loss, w, color=COLOR["logistic regression"], label="validation (app labels)")
    for i, (t, v) in enumerate(zip(L.train_log_loss, L.val_log_loss)):
        a.text(i - w / 2 - 0.01, t + 0.006, f"{t:.2f}", ha="center", fontsize=8, color=INK2)
        a.text(i + w / 2 + 0.01, v + 0.006, f"{v:.2f}", ha="center", fontsize=8, color=INK2)
    a.set_xticks(x, [SHORT[s] for s in SIGNALS], fontsize=9)
    a.set_ylabel("log loss")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right")
    a.set_title(f"Log loss per signal (C = {r['C']:g})")
    a.set_ylim(0, L.values.max() * 1.18)
    ks = sorted(cs)
    b.plot(range(len(ks)), [cs[k] for k in ks], color=COLOR["logistic regression"], lw=2, marker="o", ms=6)
    i = ks.index(float(r["C"]))
    b.scatter([i], [cs[ks[i]]], s=110, facecolor="none", edgecolor=INK, lw=1.5, zorder=5)
    b.annotate(f"chosen C = {r['C']:g}", (i, cs[ks[i]]), xytext=(10, 8), textcoords="offset points",
               fontsize=8.5, color=INK2)
    b.set_xticks(range(len(ks)), [f"{k:g}" for k in ks])
    b.set_xlabel("C (inverse regularization strength)")
    b.set_ylabel("val mean AP")
    b.set_ylim(0.85, 0.875)
    b.set_title("C search on validation")
    fig.suptitle("Logistic regression on TF-IDF (one-vs-rest, 1,599 training messages)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", y=1.04)
    note(fig, "Same label sets as the LoRA figure: training loss against keyword labels, validation against app "
              "consensus labels. The gap is much smaller than LoRA's, and C barely changes validation AP "
              "(0.860–0.867).")
    fig.tight_layout()
    save(fig, "figR2_lr_training.png")
    return L, cs, r["C"]


# ---------------------------------------------------------------- test results
def load_ci():
    c = pd.read_csv(BOOT / "ci_test250.csv")
    return c.set_index(["method", "metric"])


def interval_panel(ax, ci, metric, methods, title, xlim=(0, 1)):
    y = np.arange(len(methods))[::-1]
    for yi, m in zip(y, methods):
        if (m, metric) not in ci.index:
            ax.text(xlim[0] + 0.01, yi, "no scores (rules give only yes/no)", va="center", fontsize=8.5, color=MUTED)
            continue
        r = ci.loc[(m, metric)]
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=COLOR[m], lw=2.5, solid_capstyle="round")
        ax.scatter([r.estimate], [yi], s=70, color=COLOR[m], edgecolor="white", lw=2, zorder=5)
        ax.text(r.ci_high + 0.015, yi, f"{r.estimate:.2f}  [{r.ci_low:.2f}, {r.ci_high:.2f}]", va="center",
                fontsize=8.5, color=INK2)
    ax.set_yticks(y, [LABEL[m] for m in methods])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)


def fig_test250_macro(ci):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    interval_panel(a, ci, "macro_f1", METHODS, "Macro F1 at the frozen thresholds", (0, 1.05))
    interval_panel(b, ci, "macro_ap", METHODS, "Macro average precision (ranking, no threshold)", (0, 1.05))
    fig.suptitle("250-message test set: estimate and 95% bootstrap interval (5,000 group resamples)", x=0.01,
                 ha="left", fontsize=11, fontweight="bold", y=1.05)
    pairs = pd.read_csv(BOOT / "pairs_test250.csv").set_index(["comparison", "metric"])
    d1 = pairs.loc[("logistic regression - LoRA", "macro_f1")]
    d2 = pairs.loc[("logistic regression - LoRA", "macro_ap")]
    d3 = pairs.loc[("LoRA - keyword rules", "macro_f1")]
    note(fig, f"Paired differences: LR − LoRA macro F1 {d1.difference:+.2f} [{d1.ci_low:.2f}, {d1.ci_high:.2f}], "
              f"macro AP {d2.difference:+.2f} [{d2.ci_low:.2f}, {d2.ci_high:.2f}]; LoRA − rules macro F1 "
              f"{d3.difference:+.2f} [{d3.ci_low:.2f}, {d3.ci_high:.2f}]. "
              "Labels: final 250 labels (app consensus, human-adjudicated).", y=-0.04)
    fig.tight_layout()
    save(fig, "figR3_test250_macro.png")


def fig_test250_signals(ci):
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.0), sharey=True)
    y = np.arange(len(METHODS))[::-1]
    for ax, s in zip(axes, SIGNALS):
        for yi, m in zip(y, METHODS):
            r = ci.loc[(m, f"f1_{SIGKEY[s]}")]
            ax.plot([r.ci_low, r.ci_high], [yi, yi], color=COLOR[m], lw=2.5, solid_capstyle="round")
            ax.scatter([r.estimate], [yi], s=55, color=COLOR[m], edgecolor="white", lw=1.5, zorder=5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.grid(axis="y", visible=False)
        ax.set_title(SHORT[s], fontsize=10)
    axes[0].set_yticks(y, [LABEL[m] for m in METHODS])
    pos = pd.read_csv("data/labels/test250_final.csv")[SIGNALS].sum()
    fig.suptitle("250-message test set: F1 per signal with 95% intervals", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", y=1.06)
    note(fig, "Positives per signal: " + ", ".join(f"{SHORT[s]} {int(pos[s])}" for s in SIGNALS)
         + ". Intervals are wide (often ±0.1–0.17), so single-signal rankings are not reliable.", y=-0.03)
    fig.tight_layout()
    save(fig, "figR4_test250_signals.png")


def fig_pr_curves():
    df = load_set("test250", Path("data/splits"), Path("data/probes/probes.csv")).reset_index(drop=True)
    lab = pd.read_csv("data/labels/test250_final.csv", dtype={"msg_id": str}).set_index("msg_id")
    lab = lab.loc[df.msg_id].reset_index()
    P = predictions(df, lr_model())
    P.update(qwen_predictions("test250", df.msg_id))
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.2), sharey=True)
    for ax, s in zip(axes, SIGNALS):
        y = lab[s].astype(int).values
        for m in METHODS:
            pred, sc = P[m]
            if sc is not None:
                pr, rc, _ = precision_recall_curve(y, sc[s].values)
                ax.plot(rc, pr, color=COLOR[m], lw=1.6, drawstyle="steps-post", alpha=0.95)
            p = pred[s].values
            tp = (p * y).sum()
            prec = tp / max(p.sum(), 1)
            rec = tp / y.sum()
            ax.scatter([rec], [prec], s=60, color=COLOR[m], edgecolor="white", lw=1.8, zorder=6,
                       marker="D" if sc is None else "o")
        ax.axhline(0.8, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0, 1.03)
        ax.set_title(SHORT[s], fontsize=10)
        ax.set_xlabel("recall")
    axes[0].set_ylabel("precision")
    handles = [plt.Line2D([], [], color=COLOR[m], lw=2, marker="D" if m == "keyword rules" else "o", ms=6,
                          ls="none" if m == "keyword rules" else "-", label=LABEL[m]) for m in METHODS]
    fig.legend(handles=handles, loc="upper right", ncol=5, bbox_to_anchor=(1.0, 1.1))
    fig.suptitle("Precision-recall on the 250 test messages (dots: the frozen thresholds)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", y=1.1)
    note(fig, "Curves show every threshold; the dot is where the threshold chosen on validation landed. LR and LoRA "
              "curves lie close together; most of LR's F1 lead comes from where the dots fall (LoRA's mostly sit "
              "further left: higher precision, lower recall). Dashed line: the 0.80 precision floor used when "
              "tuning on validation. The rules have no score, so they are a single point (diamond).", y=-0.04)
    fig.tight_layout()
    save(fig, "figR5_pr_curves.png")


def fig_false_alarms():
    fa = pd.read_csv(BOOT / "ci_false_alarms.csv").set_index("method").loc[METHODS]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    y = np.arange(len(METHODS))[::-1]
    for yi, m in zip(y, METHODS):
        r = fa.loc[m]
        ax.plot([r.ci_low * 100, r.ci_high * 100], [yi, yi], color=COLOR[m], lw=2.5, solid_capstyle="round")
        ax.scatter([r.rate * 100], [yi], s=70, color=COLOR[m], edgecolor="white", lw=2, zorder=5)
        ax.text(r.ci_high * 100 + 0.08, yi, f"{r.rate * 100:.1f}%  ({int(r.flagged)} of {int(r.messages):,})",
                va="center", fontsize=8.5, color=INK2, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))  # stays readable over the cap line
    ax.axvline(2, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(2.04, len(METHODS) - 1.5, "2% cap (set on normal_val)", fontsize=8.5, color=INK2, va="center")
    ax.set_yticks(y, [LABEL[m] for m in METHODS])
    ax.set_xlim(0, 3.8)
    ax.set_xlabel("normal messages flagged (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("False alarms on 1,000 held-out normal messages (SMS ham + chat), 95% intervals")
    note(fig, "A message counts as flagged if any signal fires (8 signals for zero-/few-shot, 5 for the others). "
              "The cap was met on normal_val; zero-shot and few-shot sit at the cap on normal_test.", y=-0.06)
    fig.tight_layout()
    save(fig, "figR6_false_alarms.png")
    return fa


def fig_cost(ci):
    t = {m: json.loads(Path(f"results/{f}/timing.json").read_text())["test250"]["ms_per_message"]
         for m, f in [("zero-shot", "zeroshot"), ("few-shot", "fewshot"), ("LoRA", "lora")]}
    t["logistic regression"] = json.loads(Path("results/lr_timing.json").read_text())["ms_per_message"]
    cost = pd.read_csv("results/method_cost.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for m in ["logistic regression", "zero-shot", "few-shot", "LoRA"]:
        r = ci.loc[(m, "macro_f1")]
        ax.plot([t[m], t[m]], [r.ci_low, r.ci_high], color=COLOR[m], lw=2.5, solid_capstyle="round")
        ax.scatter([t[m]], [r.estimate], s=80, color=COLOR[m], edgecolor="white", lw=2, zorder=5)
        train = cost.loc[m, "train_seconds"]
        if train == 0:
            tr = "no training"
        elif m == "logistic regression":
            tr = f"train {train:.1f} s (CPU)"
        else:
            tr = f"train {train:.0f} s (L4)"
        ax.annotate(f"{LABEL[m]}\n{t[m]:,.1f} ms/msg · {tr}", (t[m], r.estimate),
                    xytext=(10, 8) if m == "logistic regression" else (10, 0),  # LR's label clears LoRA's interval
                    textcoords="offset points", fontsize=8.5, color=INK2,
                    va="bottom" if m == "logistic regression" else "center")
    ax.set_xscale("log")
    ax.set_xlim(0.05, 20000)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("scoring time per message, ms (log scale)")
    ax.set_ylabel("test250 macro F1")
    ax.set_title("Quality vs cost")
    note(fig, "LR timed on a laptop CPU (pool test split); Qwen methods on an NVIDIA L4 (test250). Zero-/few-shot run "
              "8 prompts per message; LoRA one forward pass. Keyword rules not timed.", y=-0.04)
    fig.tight_layout()
    save(fig, "figR7_cost.png")
    return t


def fig_probes():
    p = pd.read_csv(BOOT / "ci_probes.csv").set_index(["method", "metric"])
    sigs = ["age_probing", "secrecy", "platform_migration"]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    y0 = np.arange(len(sigs))[::-1] * 1.0
    for k, m in enumerate(["zero-shot", "few-shot"]):
        for yi, s in zip(y0, sigs):
            r = p.loc[(m, f"f1_{SIGKEY[s]}")]
            yy = yi + (0.17 if k == 0 else -0.17)
            ax.plot([r.ci_low, r.ci_high], [yy, yy], color=COLOR[m], lw=2.5, solid_capstyle="round")
            ax.scatter([r.estimate], [yy], s=65, color=COLOR[m], edgecolor="white", lw=2, zorder=5)
            ax.text(1.02, yy, f"{r.estimate:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]", va="center", fontsize=8.5,
                    color=INK2)
    ax.set_yticks(y0, [SHORT[s] for s in sigs])
    ax.set_xlim(0, 1.3)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 at the frozen thresholds")
    ax.legend(handles=[plt.Line2D([], [], color=COLOR[m], lw=2.5, marker="o", label=LABEL[m])
                       for m in ["zero-shot", "few-shot"]], loc="lower left")
    ax.set_title("Probe-only signals on 50 synthetic probes (no training labels), 95% intervals")
    note(fig, "Probes and their labels were written by Claude (11–12 positives per signal). Intervals overlap, so "
              "the few-shot gain is suggestive. On the real 250 (almost no such signals) few-shot still flags secrecy "
              "on 57 and platform migration on 78 messages.", y=-0.05)
    fig.tight_layout()
    save(fig, "figR8_probes.png")
    return p


def main():
    style()
    h, best = fig_lora_training()
    L, cs, C = fig_lr_training()
    ci = load_ci()
    fig_test250_macro(ci)
    fig_test250_signals(ci)
    fig_pr_curves()
    fa = fig_false_alarms()
    t = fig_cost(ci)
    p = fig_probes()

    ci_tab = ci.reset_index()
    ci_tab["value"] = ci_tab.apply(lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1)
    wide = ci_tab.pivot(index="method", columns="metric", values="value").loc[METHODS]
    wide = wide[["macro_p", "macro_r", "macro_f1", "macro_ap"] + [f"f1_{SIGKEY[s]}" for s in SIGNALS]]
    hh = h[["epoch", "train_loss", "val_loss", "val_macro_ap", "train_seconds"]].copy()
    hh["kept"] = np.where(hh.epoch == best, "yes", "")
    t_ = ["# Results tables (Team 8)\n",
          "Made by `src/results_report.py` from committed result files. Test numbers: final 250 labels; intervals: "
          "95% bootstrap over groups (`results/bootstrap/`).\n",
          "## R1. LoRA training log\n", md(hh, index=False), "",
          f"## R2. Logistic regression: log loss per signal (C = {C:g})\n",
          md(L.rename(index=SHORT).rename_axis("signal")), "",
          "C search (val mean AP): " + ", ".join(f"C={k:g}: {v}" for k, v in sorted(cs.items())), "",
          "## R3/R4. Test 250: estimate [95% interval]\n", md(wide.rename(index=LABEL)), "",
          "## Paired differences (test 250)\n", md(pd.read_csv(BOOT / "pairs_test250.csv"), index=False), "",
          "## R6. False alarms on normal_test\n", md(fa.rename(index=LABEL)), "",
          "## R7. Scoring time (ms per message)\n",
          md(pd.Series(t, name="ms_per_message").rename(index=LABEL).to_frame()), "",
          "## R8. Probes (50, synthetic)\n", md(p.reset_index(), index=False), ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables.md").write_text("\n".join(t_), encoding="utf-8")
    print("wrote", OUT / "tables.md")


if __name__ == "__main__":
    main()
