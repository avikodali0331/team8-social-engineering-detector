r"""
Data description for the report and the final presentation (Team 8): figures, tables and example messages,
all made from the frozen data and label files (nothing here is tuned or chosen from model results).

Writes to report/data/:
  figs/fig1_length_by_source.png      words per message, one panel per source (email chunks are capped at 60)
  figs/fig2_set_composition.png       which sources make up each experiment set
  figs/fig3_rules_vs_apps_poolval.png positives per signal on the 200 pool val messages: keyword rules vs app labels
  figs/fig5_test250_by_source.png     positives per signal in the 250 test set, split by source
  figs/fig6_test250_cooccurrence.png  how often signals appear together, and signals per message (250 test set)
  figs/fig4_label_agreement.png       Cohen's kappa per signal: human vs human, Claude vs ChatGPT, consensus vs humans
  tables.md                           every table, with the numbers behind the figures
  examples.md                         example messages (by source, by signal, rules vs guide, probes)

Example messages are hand-picked by msg_id (listed below) from pool val and pool train (not the test sets), so the
report can quote them without exposing test messages; probe examples come from data/probes/probes.csv.

Usage (from the project folder, with PYTHONPATH=src):
    python src\data_report.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("report/data")
FIGS = OUT / "figs"
TRAINED = ["urgency", "fake_authority", "info_request", "gift_offer", "too_good_to_be_true"]
PROBE = ["age_probing", "secrecy", "platform_migration"]
SHORT = {"urgency": "Urgency", "fake_authority": "Fake authority", "info_request": "Info request",
         "gift_offer": "Gift offer", "too_good_to_be_true": "Too good to be true", "age_probing": "Age probing",
         "secrecy": "Secrecy", "platform_migration": "Platform migration"}
SOURCES = ["phishing", "spam", "legit_email", "ham", "chat"]
SOURCE_NAME = {"phishing": "Phishing email (Nazario)", "spam": "SMS spam (UCI)", "legit_email": "Legit email (Nazario)",
               "ham": "SMS ham (UCI)", "chat": "Chat (DailyDialog)", "probe": "Synthetic probes"}

# reference palette (dataviz skill), light mode, slots in fixed order; validated as a set (adjacent pairs)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SOURCE_COLOR = dict(zip(SOURCES + ["probe"], SERIES))
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#ffffff"

EXAMPLES_SOURCE = [("phishing", "m083345"), ("phishing", "m079739"), ("spam", "m091091"),
                   ("legit_email", "m085644"), ("ham", "m089849"), ("chat", "m017829")]
EXAMPLES_SIGNAL = {"urgency": "m083345", "fake_authority": "m090309", "info_request": "m080008",
                   "gift_offer": "m091091", "too_good_to_be_true": "m088912"}
EXAMPLES_RULES = [  # (msg_id, signal, what happened)
    ("m082868", "urgency", "rules miss it: no keyword, but the threat of suspension pushes the reader to act"),
    ("m082306", "fake_authority", "rules miss it: a brand (Dropbox) is impersonated without the words the rules look for"),
    ("m092286", "too_good_to_be_true", "rules miss it: an unearned 2,000 pound award without the rules' prize phrases"),
    ("m081793", "urgency", "rules fire on \"urgent\", but the message does not ask the reader to do anything for the sender"),
    ("m091796", "urgency", "rules fire on \"urgently\" in an ordinary personal message"),
]
EXAMPLES_PROBE = [  # (text prefix, signal or None for a near miss)
    ("To unlock the free skins", "age_probing"),
    ("How old was your dog", None),
    ("our little secret ok?", "secrecy"),
    ("We're planning Dad's retirement party", None),
    ("I'm not on this site much", "platform_migration"),
    ("Did you see the video Jake posted", None),
]


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9,
    })


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGS / name)


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return f"{int(v):,}" if float(v).is_integer() and abs(v) >= 2 else f"{v:.2f}"
    return str(v)


def md_table(df: pd.DataFrame, index=True) -> str:
    d = df.reset_index().rename(columns={"index": ""}) if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def load():
    msgs = pd.read_csv("data/processed/messages.csv", dtype={"msg_id": str})
    pool = pd.read_csv("data/splits/pool.csv", dtype={"msg_id": str})
    sets = {
        "Pool train": pool[pool.split == "train"], "Pool val": pool[pool.split == "val"],
        "Pool test": pool[pool.split == "test"],
        "Normal val": pd.read_csv("data/splits/normal_val.csv", dtype={"msg_id": str}),
        "Normal test": pd.read_csv("data/splits/normal_test.csv", dtype={"msg_id": str}),
        "Test 250": pd.read_csv("data/labels/test250_final.csv", dtype={"msg_id": str}),
        "Probes": pd.read_csv("data/probes/probes.csv", dtype={"msg_id": str}),
    }
    poolval = pd.read_csv("data/llm_labels/poolval/consensus.csv", dtype={"msg_id": str})
    check60 = pd.read_csv("annotation/check60_final.csv", dtype={"msg_id": str})
    agree = pd.read_csv("results/label_agreement.csv")
    log = json.loads(Path("data/processed/prepare_log.json").read_text())
    return msgs, pool, sets, poolval, check60, agree, log


# ------------------------------------------------------------------ figures
def fig_length(msgs):
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.8), sharey=False)
    bins = np.arange(0, 85, 5)
    for ax, src in zip(axes, SOURCES):
        w = msgs.loc[msgs.source_label == src, "n_words"].clip(upper=80)
        ax.hist(w, bins=bins, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
        med = int(msgs.loc[msgs.source_label == src, "n_words"].median())
        ax.set_title(SOURCE_NAME[src].split(" (")[0], fontsize=10, pad=24)
        ax.text(0, 1.04, f"n = {len(w):,}, median {med} words", transform=ax.transAxes, fontsize=8.5,
                color=INK2, va="bottom")
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_xticklabels(["0", "20", "40", "60", "80+"])
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    axes[0].set_ylabel("messages")
    fig.supxlabel("words per message", fontsize=10, color=INK2, y=-0.02)
    fig.suptitle("Message length by source (all 92,691 cleaned messages; emails are cut into chunks of at most 60 words)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "fig1_length_by_source.png")


def fig_composition(sets):
    names = list(sets)
    rows = []
    for n in names:
        lab = sets[n].source_label.value_counts()
        rows.append({s: int(lab.get(s, 0)) for s in SOURCES + ["probe"]})
    comp = pd.DataFrame(rows, index=names)
    share = comp.div(comp.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    for src in SOURCES + ["probe"]:
        vals = share[src].values
        if vals.sum() == 0:
            continue
        ax.barh(y, vals, left=left, height=0.62, color=SOURCE_COLOR[src], edgecolor=SURFACE, linewidth=2,
                label=SOURCE_NAME[src])
        for yi, l, v, cnt in zip(y, left, vals, comp[src].values):
            if v >= 0.05:
                ax.text(l + v / 2, yi, f"{cnt:,}", ha="center", va="center", fontsize=8.5, color=INK)
        left += vals
    for yi, n in zip(y, names):
        ax.text(1.01, yi, f"{int(comp.loc[n].sum()):,}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5)
    ax.set_title("Sources in each experiment set (labels inside bars = messages; right = set size)", pad=38)
    fig.tight_layout()
    save(fig, "fig2_set_composition.png")
    return comp


def fig_rules_vs_apps(pool, poolval):
    kw = pool.set_index("msg_id").loc[poolval.msg_id]
    rows = []
    for s in TRAINED:
        m = poolval[s].notna().values
        rows.append({"signal": SHORT[s], "labeled": int(m.sum()), "keyword rules": int(kw[s].values[m].sum()),
                     "app consensus": int(poolval[s][m].sum())})
    df = pd.DataFrame(rows).set_index("signal")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = np.arange(len(df))
    w = 0.36
    for i, (col, color) in enumerate([("keyword rules", SERIES[0]), ("app consensus", SERIES[1])]):
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), df[col], width=w, color=color, label=col.capitalize())
        for b, v in zip(bars, df[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, str(v), ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(df.index)
    ax.set_ylabel("positive messages")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_ylim(0, df[["keyword rules", "app consensus"]].values.max() * 1.15)
    ax.set_title("Same 200 validation messages, two labelings: the keyword rules miss many signals the guide counts")
    fig.tight_layout()
    save(fig, "fig3_rules_vs_apps_poolval.png")
    return df


def fig_test250_by_source(t250):
    pos = t250.groupby("source_label")[TRAINED].sum().reindex(SOURCES).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = np.arange(len(TRAINED))
    bottom = np.zeros(len(TRAINED))
    for src in SOURCES:
        vals = pos.loc[src].values
        if vals.sum() == 0:
            continue
        ax.bar(x, vals, bottom=bottom, width=0.6, color=SOURCE_COLOR[src], edgecolor=SURFACE, linewidth=2,
               label=SOURCE_NAME[src])
        for xi, b, v in zip(x, bottom, vals):
            if v >= 6:
                ax.text(xi, b + v / 2, str(v), ha="center", va="center", fontsize=8.5, color=INK)
        bottom += vals
    for xi, tot in zip(x, bottom):
        ax.text(xi, tot + 1, f"{int(tot)}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[s] for s in TRAINED])
    ax.set_ylabel("positive messages")
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("250-message test set: positives per signal by source (legit email, ham and chat: none)")
    fig.tight_layout()
    save(fig, "fig5_test250_by_source.png")
    return pos


def fig_cooccurrence(t250):
    Y = t250[TRAINED].astype(int).values
    co = Y.T @ Y
    n_sig = Y.sum(axis=1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    im = ax1.imshow(co, cmap=cmap, vmin=0, vmax=co.max())
    for i in range(len(TRAINED)):
        for j in range(len(TRAINED)):
            ax1.text(j, i, str(co[i, j]), ha="center", va="center", fontsize=9,
                     color="white" if co[i, j] > co.max() * 0.55 else INK)
    labels = [SHORT[s].replace(" to be true", "\nto be true") for s in TRAINED]
    ax1.set_xticks(range(len(TRAINED)))
    ax1.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
    ax1.set_yticks(range(len(TRAINED)))
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.grid(False)
    for sp in ax1.spines.values():
        sp.set_visible(False)
    ax1.set_title("Messages with both signals\n(diagonal = messages with that signal)", fontsize=10)
    counts = pd.Series(n_sig).value_counts().reindex(range(0, 6), fill_value=0)
    bars = ax2.bar(counts.index, counts.values, color=SERIES[0], width=0.6)
    for b, v in zip(bars, counts.values):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylim(0, counts.max() * 1.14)
    ax2.set_xticks(range(0, 6))
    ax2.set_xlabel("signals per message (5 trained signals)")
    ax2.set_ylabel("messages")
    ax2.grid(axis="x", visible=False)
    ax2.set_title("Signals per message", fontsize=10)
    fig.suptitle("250-message test set: most messages with a signal show two or more", x=0.01, ha="left", fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig6_test250_cooccurrence.png")
    return pd.DataFrame(co, index=[SHORT[s] for s in TRAINED], columns=[SHORT[s] for s in TRAINED]), counts


def fig_agreement(agree, poolval_kappa):
    comps = [("human_vs_human", "Human vs human (60)"), ("claude_vs_chatgpt", "Claude vs ChatGPT (250)"),
             ("consensus_vs_humans", "App consensus vs settled human labels (60)")]
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    x = np.arange(len(TRAINED))
    w = 0.26
    for i, (key, name) in enumerate(comps):
        d = agree[agree.comparison == key].set_index("signal").loc[TRAINED, "kappa"]
        bars = ax.bar(x + (i - 1) * (w + 0.02), d.values, width=w, color=SERIES[i], label=name)
        for b, v in zip(bars, d.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[s] for s in TRAINED])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Cohen's kappa")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=3, fontsize=8)
    ax.set_title("Label agreement per signal (cells both sides decided)")
    fig.tight_layout()
    save(fig, "fig4_label_agreement.png")


# ------------------------------------------------------------------ tables and examples
def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def tables(msgs, pool, sets, poolval, check60, agree, log, comp, rv, pos250, co, nsig):
    t = ["# Data tables (generated by `src/data_report.py`; do not edit by hand)\n"]

    funnel = pd.DataFrame({"raw messages (emails split into <=60-word chunks)": log["raw_messages"],
                           "after cleaning (language/junk filter)": log["after_cleaning"],
                           "after exact dedup": log["after_exact_dedup"],
                           "after near dedup (final)": log["after_near_dedup"],
                           "groups (emails / dialogues)": log["final_groups_by_label"],
                           "median words": log["final_words_median_by_label"]}).reindex(SOURCES)
    funnel.index = pd.Index([SOURCE_NAME[s] for s in funnel.index], name="source")
    funnel.loc["Total"] = funnel.sum(numeric_only=True)
    funnel.loc["Total", "median words"] = int(msgs.n_words.median())
    funnel = funnel.astype(int)
    t += ["## Table 1. Corpora and cleaning funnel (messages)\n", md_table(funnel), ""]

    rows = []
    use = {"Pool train": "train LR / LoRA; few-shot examples", "Pool val": "pick C, epoch, thresholds",
           "Pool test": "keyword-labeled check (Part A)", "Normal val": "2% false-alarm cap (tuning)",
           "Normal test": "false-alarm rate (test)", "Test 250": "primary test set",
           "Probes": "probe-only signals (test)"}
    lab = {"Pool train": "keyword rules", "Pool val": "keyword rules + app consensus",
           "Pool test": "keyword rules", "Normal val": "none (all treated as normal)",
           "Normal test": "none (all treated as normal)",
           "Test 250": "app consensus + human (60 double-labeled, 47 adjudicated)",
           "Probes": "intended labels (synthetic, written by Claude)"}
    for n, df in sets.items():
        r = {"set": n, "messages": len(df)}
        r.update({SOURCE_NAME[s].split(" (")[0]: int(comp.loc[n, s]) for s in SOURCES + ["probe"] if comp[s].sum()})
        r.update({"labels": lab[n], "used for": use[n]})
        rows.append(r)
    t += ["## Table 2. Experiment sets\n", md_table(pd.DataFrame(rows).fillna(0), index=False), "",
          "Splits are by group (email or dialogue), so chunks of one email never cross sets; the 30 pilot messages "
          "and their 31 groups are excluded from everything.", ""]

    prev = {}
    tr = sets["Pool train"]
    prev["Pool train (keyword, 1,599)"] = {SHORT[s]: int(tr[s].sum()) for s in TRAINED}
    va = sets["Pool val"]
    prev["Pool val (keyword, 200)"] = {SHORT[s]: int(va[s].sum()) for s in TRAINED}
    prev["Pool val (app consensus, labeled cells)"] = {
        SHORT[s]: f"{int(poolval[s].sum())} / {int(poolval[s].notna().sum())}" for s in TRAINED + PROBE}
    t250 = sets["Test 250"]
    prev["Test 250 (final, 250)"] = {SHORT[s]: int(t250[s].sum()) for s in TRAINED + PROBE}
    prev["Check 60 (settled human, 60)"] = {SHORT[s]: int(check60[s].sum()) for s in TRAINED + PROBE}
    pr = sets["Probes"]
    prev["Probes (intended, 50)"] = {SHORT[s]: int(pr[s].sum()) for s in PROBE}
    pt = pd.DataFrame(prev).T.reindex(columns=[SHORT[s] for s in TRAINED + PROBE]).astype(object)
    pt.index.name = "set (labels, messages)"
    t += ["## Table 3. Positives per signal in each labeled set\n",
          "Pool val app consensus is shown as positives / cells with consensus (blank cells are left out).\n",
          md_table(pt.fillna("")), ""]

    nosig = {n: f"{int((df[TRAINED].sum(axis=1) == 0).sum())} / {len(df)}" for n, df in
             [("Pool train (keyword)", sets["Pool train"]), ("Pool val (keyword)", sets["Pool val"]),
              ("Test 250 (final)", t250)]}
    t += ["Messages with none of the 5 trained signals: " + "; ".join(f"{k} {v}" for k, v in nosig.items()) + ".", ""]

    t += ["## Table 4. Keyword rules vs app consensus on the 200 pool val messages (cells with consensus)\n",
          md_table(rv), ""]
    kw = pool.set_index("msg_id").loc[poolval.msg_id]
    rows = []
    for s in TRAINED:
        m = poolval[s].notna().values
        a, b = kw[s].values[m], poolval[s][m].astype(int).values
        rows.append({"signal": SHORT[s], "agreement": round(float((a == b).mean()), 2),
                     "kappa": round(float(kappa(a, b)), 2), "rules miss (app 1, rules 0)": int(((b == 1) & (a == 0)).sum()),
                     "rules false alarm (app 0, rules 1)": int(((b == 0) & (a == 1)).sum())})
    t += [md_table(pd.DataFrame(rows), index=False), ""]

    p5 = pos250.rename(columns=SHORT)
    p5.index = pd.Index([SOURCE_NAME[s] for s in p5.index], name="source")
    t += ["## Table 5. Test 250: positives per signal by source\n", md_table(p5), ""]
    co.index.name = "signal"
    t += ["## Table 6. Test 250: co-occurrence (messages with both signals; diagonal = messages with the signal)\n",
          md_table(co), "",
          "Signals per message: " + ", ".join(f"{k}: {v}" for k, v in nsig.items()) + ".", ""]

    ag = agree[agree.signal.isin(TRAINED)].copy()
    ag["signal"] = ag.signal.map(SHORT)
    piv = ag.pivot(index="signal", columns="comparison", values="kappa").reindex([SHORT[s] for s in TRAINED])
    piv = piv[["human_vs_human", "claude_vs_chatgpt", "consensus_vs_humans"]].round(2)
    piv.columns = ["human vs human (60)", "Claude vs ChatGPT (250)", "consensus vs settled humans (60)"]
    pk = {}
    for s in TRAINED:
        a, b = poolval[f"claude_{s}"], poolval[f"chatgpt_{s}"]
        m = a.notna() & b.notna()
        pk[SHORT[s]] = round(float(kappa(a[m].astype(int), b[m].astype(int))), 2)
    piv["Claude vs ChatGPT (pool val 200)"] = pd.Series(pk)
    t += ["## Table 7. Label agreement (Cohen's kappa, cells both sides decided)\n", md_table(piv), ""]

    (OUT / "tables.md").write_text("\n".join(t), encoding="utf-8")
    print("wrote", OUT / "tables.md")


def examples(msgs, sets, poolval, pool):
    text = msgs.set_index("msg_id").text
    kw = pool.set_index("msg_id")
    pv = poolval.set_index("msg_id")
    e = ["# Example messages (generated by `src/data_report.py`)\n",
         "Picked by hand from pool train and pool val (not the test sets). `<URL>` and `<EMAIL>` are the cleaning "
         "placeholders. Messages are quoted exactly as they appear after cleaning.\n",
         "## By source\n", "| source | message | signals (labels) |", "|---|---|---|"]
    for src, mid in EXAMPLES_SOURCE:
        sig = [SHORT[s] for s in TRAINED if (pv.loc[mid, s] == 1 if mid in pv.index else kw.loc[mid, s] == 1)]
        e.append(f"| {SOURCE_NAME[src]} | {text[mid]} | {', '.join(sig) or 'none'} |")
    e += ["", "## One example per trained signal (app consensus and keyword rules agree)\n",
          "| signal | message | source | all signals (app consensus) |", "|---|---|---|---|"]
    for s, mid in EXAMPLES_SIGNAL.items():
        sig = [SHORT[x] for x in TRAINED if pv.loc[mid, x] == 1]
        e.append(f"| {SHORT[s]} | {text[mid]} | {SOURCE_NAME[kw.loc[mid, 'source_label']]} | {', '.join(sig)} |")
    e += ["", "## Where the keyword rules and the guide disagree (pool val)\n",
          "| message | signal | keyword rules | app consensus | why |", "|---|---|---|---|---|"]
    for mid, s, why in EXAMPLES_RULES:
        e.append(f"| {text[mid]} | {SHORT[s]} | {int(kw.loc[mid, s])} | {int(pv.loc[mid, s])} | {why} |")
    probes = sets["Probes"]
    e += ["", "## Probes (synthetic, written by Claude; intended labels)\n",
          "| message | intended label |", "|---|---|"]
    for prefix, s in EXAMPLES_PROBE:
        row = probes[probes.text.str.startswith(prefix)].iloc[0]
        lab = SHORT[s] if s else "near miss: no probe signal"
        if s:
            others = [SHORT[x] for x in PROBE if row[x] == 1 and x != s]
            lab += (" (+ " + ", ".join(others) + ")") if others else ""
        e.append(f"| {row.text} | {lab} |")
    e.append("")
    (OUT / "examples.md").write_text("\n".join(e), encoding="utf-8")
    print("wrote", OUT / "examples.md")


def main():
    style()
    msgs, pool, sets, poolval, check60, agree, log = load()
    fig_length(msgs)
    comp = fig_composition(sets)
    rv = fig_rules_vs_apps(pool, poolval)
    pos250 = fig_test250_by_source(sets["Test 250"])
    co, nsig = fig_cooccurrence(sets["Test 250"])
    fig_agreement(agree, None)
    tables(msgs, pool, sets, poolval, check60, agree, log, comp, rv, pos250, co, nsig)
    examples(msgs, sets, poolval, pool)


if __name__ == "__main__":
    main()
