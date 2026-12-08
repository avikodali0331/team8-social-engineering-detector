"""
Round 2 results: tables, 95% bootstrap intervals and figures, from the saved scores and frozen thresholds
(nothing is tuned or rescored here). Methods without score files yet are skipped and listed.

Sets
  test2 + normal_test2  the clean comparison: 222 unseen messages (labels data/labels/test2_final.csv) and 1,000
                        unseen normal messages. Macro over urgency, fake_authority and info_request only (test2
                        has 10 gift_offer and 0 too_good_to_be_true positives; gift_offer is shown per signal).
  test250 (seen)        the round-1 test set, all 5 trained signals. Already used in round 1, so these numbers
                        are reported as "test set already seen".
  probes                probe-only signals, prompted methods only; plus how often each probe-only signal fires on
                        the real scams of test2 and test250 (which have no probe-only positives).
Methods: keyword rules, round 1's frozen LR / zero-shot / few-shot / LoRA, and the round-2 methods in
results/round2/<key>/ (see METHODS).

Intervals: groups (group_id) resampled with replacement, B = 5,000, seed 8, percentile; the same resamples for every
method, so differences between methods are paired (pairs_*.csv).

Writes results/round2/report/*.csv and report/round2/ (figures + tables.md).

Usage (from the project folder, with PYTHONPATH=src):
    python src/round2_report.py --validation-only   # tuning summary only; reads no test set
    python src/round2_report.py
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bootstrap_ci import ci, group_weights, prf
from data_report import INK2, MUTED, SERIES, SHORT, style
from keyword_rules import SIGNALS as TRAINED
from keyword_rules import label_frame
from qwen_prompt import PROBE, load_set

R2 = Path("results/round2")
TABLES = R2 / "report"
FIGS = Path("report/round2")
# key, label, family, folder (None: keyword rules, computed from the text)
METHODS = [
    ("rules", "Keyword rules", "rules", None),
    ("r1_lr", "LR, round 1", "lr", R2 / "r1_lr"),
    ("lr_keyword", "LR, keyword labels", "lr", R2 / "lr_keyword"),
    ("lr_app", "LR, app labels", "lr", R2 / "lr_app"),
    ("r1_zeroshot", "Zero-shot 1.5B, round 1", "zeroshot", Path("results/zeroshot")),
    ("zeroshot15", "Zero-shot 1.5B, round 2", "zeroshot", R2 / "zeroshot15"),
    ("zeroshot7", "Zero-shot 7B", "zeroshot", R2 / "zeroshot7"),
    ("r1_fewshot", "Few-shot 1.5B, round 1", "fewshot", Path("results/fewshot")),
    ("fewshot15", "Few-shot 1.5B, round 2", "fewshot", R2 / "fewshot15"),
    ("r1_lora", "LoRA 1.5B, round 1", "lora", Path("results/lora")),
    ("lora15_keyword", "LoRA 1.5B, keyword labels", "lora", R2 / "lora15_keyword"),
    ("lora15_app", "LoRA 1.5B, app labels", "lora", R2 / "lora15_app"),
    ("lora7_keyword", "QLoRA 7B, keyword labels", "lora", R2 / "lora7_keyword"),
    ("lora7_app", "QLoRA 7B, app labels", "lora", R2 / "lora7_app"),
    ("avg_lr_lora15_app", "LR + LoRA 1.5B average, app labels", "avg", R2 / "avg_lr_lora15_app"),
]
LABEL = {k: lab for k, lab, _, _ in METHODS}
FAMILY = {k: f for k, _, f, _ in METHODS}
FOLDER = {k: d for k, _, _, d in METHODS}
COLOR = dict(zip(["rules", "lr", "zeroshot", "fewshot", "lora", "avg"], SERIES))
PAIRS = [  # (a, b): a - b
    ("lr_app", "lr_keyword"), ("lora15_app", "lora15_keyword"), ("lora7_app", "lora7_keyword"),  # labels
    ("lora7_app", "lora15_app"), ("lora7_keyword", "lora15_keyword"), ("zeroshot7", "zeroshot15"),  # model size
    ("lr_app", "r1_lr"), ("lora15_app", "r1_lora"), ("fewshot15", "r1_fewshot"), ("zeroshot15", "r1_zeroshot"),
    ("avg_lr_lora15_app", "lr_app"), ("avg_lr_lora15_app", "lora15_app"), ("lr_app", "lora15_app"),
    ("lr_app", "rules"), ("lora15_app", "rules"),
]
SETS = {"test2": {"labels": Path("data/labels/test2_final.csv"), "signals": TRAINED[:3], "extra": ["gift_offer"],
                  "normal": "normal_test2"},
        "test250": {"labels": Path("data/labels/test250_final.csv"), "signals": TRAINED, "extra": [],
                    "normal": None}}
SPLITS, PROBES = Path("data/splits"), Path("data/probes/probes.csv")


# ---------------------------------------------------------------- predictions and metrics

def predictions(key, set_name, df):
    """(0/1 predictions, scores or None) for the messages of df at the frozen thresholds; None if not scored."""
    if key == "rules":
        return label_frame(df[["text"]])[TRAINED].reset_index(drop=True), None
    path = FOLDER[key] / f"scores_{set_name}.csv"
    if not path.exists():
        return None
    sc = pd.read_csv(path, dtype={"msg_id": str}).set_index("msg_id")
    missing = set(df.msg_id) - set(sc.index)
    if missing:
        raise SystemExit(f"{path} lacks {len(missing)} messages of {set_name}")
    th = json.loads((FOLDER[key] / "thresholds.json").read_text())["thresholds"]
    sc = sc.loc[df.msg_id].reset_index(drop=True)
    cols = [s for s in th if s in sc]
    return pd.DataFrame({s: (sc[s] >= th[s]).astype(int) for s in cols}), sc[cols]


def ap_resamples(y, s, W):
    """Weighted average precision (as sklearn) for every row of W at once; NaN where a resample has no positive."""
    order = np.argsort(-s, kind="mergesort")
    y, s, W = y[order].astype(float), s[order], W[:, order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last position of each distinct score
    tp = np.cumsum(W * y, axis=1)[:, last]
    fp = np.cumsum(W * (1 - y), axis=1)[:, last]
    pos = tp[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = tp / pos
    gain = np.diff(np.c_[np.zeros(len(W)), rec], axis=1)
    out = (gain * prec).sum(axis=1)
    out[pos[:, 0] == 0] = np.nan
    return out


def evaluate(set_name, B, seed):
    cfg = SETS[set_name]
    df = load_set(set_name, SPLITS, PROBES).reset_index(drop=True)
    lab = pd.read_csv(cfg["labels"], dtype={"msg_id": str}).set_index("msg_id").loc[df.msg_id].reset_index()
    W = group_weights(df.group_id.values, B, np.random.default_rng(seed))
    one = np.ones((1, len(df)))
    sigs, shown = cfg["signals"], cfg["signals"] + cfg["extra"]
    rows, cis, boot, skipped = [], [], {}, []
    for key in LABEL:
        got = predictions(key, set_name, df)
        if got is None:
            skipped.append(key)
            continue
        P, sc = got
        stats = {}
        for s in shown:
            y = lab[s].astype(int).values
            p = P[s].values
            pr, rc, f1 = (v[0] for v in prf(y, p, one))
            ap = float(ap_resamples(y, sc[s].values, one)[0]) if sc is not None and y.any() else np.nan
            rows.append({"method": key, "signal": s, "precision": pr, "recall": rc, "f1": f1, "ap": ap,
                         "positives": int(y.sum()), "flagged": int(p.sum())})
            if s in sigs:
                stats[s] = prf(y, p, W) + ((ap_resamples(y, sc[s].values, W),) if sc is not None else ())
            else:
                stats[s] = prf(y, p, W)
        boot[key] = {"macro_precision": np.mean([stats[s][0] for s in sigs], axis=0),
                     "macro_recall": np.mean([stats[s][1] for s in sigs], axis=0),
                     "macro_f1": np.mean([stats[s][2] for s in sigs], axis=0)}
        if sc is not None:
            boot[key]["macro_ap"] = np.mean([stats[s][3] for s in sigs], axis=0)
        for s in shown:
            boot[key][f"f1_{s}"] = stats[s][2]
    per = pd.DataFrame(rows)
    macro = per[per.signal.isin(sigs)].groupby("method", sort=False)[["precision", "recall", "f1", "ap"]].mean()
    macro.loc[macro.index == "rules", "ap"] = np.nan
    for key, b in boot.items():
        for metric, arr in b.items():
            if metric.startswith("macro_"):
                est = macro.loc[key, metric.split("_", 1)[1]]
            else:
                est = per[(per.method == key) & (per.signal == metric[3:])].f1.iloc[0]
            lo, hi = ci(arr)
            cis.append({"method": key, "metric": metric, "estimate": round(float(est), 4),
                        "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    pairs = []
    for a, b in PAIRS:
        if a not in boot or b not in boot:
            continue
        for metric in ["macro_f1", "macro_ap"]:
            if metric in boot[a] and metric in boot[b]:
                d = boot[a][metric] - boot[b][metric]
                lo, hi = ci(d)
                col = metric.split("_", 1)[1]
                pairs.append({"comparison": f"{a} - {b}", "metric": metric,
                              "difference": round(float(macro.loc[a, col] - macro.loc[b, col]), 4),
                              "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                              "share_resamples_diff_le_0": round(float(np.mean(d[~np.isnan(d)] <= 0)), 4)})
    table = macro.round(4).rename(columns=lambda c: f"macro_{c}")
    wide = per.pivot(index="method", columns="signal", values="f1")[shown].round(4)
    table = table.join(wide.rename(columns=lambda c: f"f1_{c}"))
    table.insert(0, "label", [LABEL[k] for k in table.index])
    meta = {"messages": len(df), "groups": int(df.group_id.nunique()), "macro_over": sigs,
            "positives": {s: int(lab[s].sum()) for s in shown}, "skipped_not_scored": skipped}
    return table, per, pd.DataFrame(cis), pd.DataFrame(pairs), meta


def false_alarms(set_name, B, seed):
    df = load_set(set_name, SPLITS, PROBES).reset_index(drop=True)
    W = group_weights(df.group_id.values, B, np.random.default_rng(seed))
    rows = []
    for key in LABEL:
        got = predictions(key, set_name, df)
        if got is None:
            continue
        flagged = got[0].any(axis=1).astype(float).values
        b = (W @ flagged) / W.sum(axis=1)
        lo, hi = ci(b)
        rows.append({"method": key, "label": LABEL[key], "flagged": int(flagged.sum()), "messages": len(df),
                     "rate": round(flagged.mean(), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                     "share_resamples_above_2pct": round(float(np.mean(b > 0.02)), 4),
                     **{f"flags_{s}": int(got[0][s].sum()) for s in got[0]}})
    return pd.DataFrame(rows)


def probes(B, seed):
    pr = load_set("probes", SPLITS, PROBES).reset_index(drop=True)
    W = group_weights(pr.msg_id.values, B, np.random.default_rng(seed))
    one = np.ones((1, len(pr)))
    real = {n: load_set(n, SPLITS, PROBES).reset_index(drop=True) for n in ["test2", "test250"]}
    rows = []
    for key in LABEL:
        got = predictions(key, "probes", pr)
        if got is None or not any(s in got[0] for s in PROBE):
            continue
        P, sc = got
        fires = {n: predictions(key, n, d) for n, d in real.items()}
        for s in PROBE:
            y = pr[s].astype(int).values
            f1 = prf(y, P[s].values, one)[2][0]
            lo, hi = ci(prf(y, P[s].values, W)[2])
            ap = ap_resamples(y, sc[s].values, one)[0]
            alo, ahi = ci(ap_resamples(y, sc[s].values, W))
            row = {"method": key, "label": LABEL[key], "signal": s, "f1": round(f1, 4), "f1_ci_low": round(lo, 4),
                   "f1_ci_high": round(hi, 4), "ap": round(ap, 4), "ap_ci_low": round(alo, 4),
                   "ap_ci_high": round(ahi, 4), "positives": int(y.sum()), "flagged": int(P[s].sum())}
            for n, d in real.items():
                row[f"flagged_on_{n}"] = int(fires[n][0][s].sum()) if fires[n] is not None else None
                row[f"{n}_messages"] = len(d)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- validation and cost

def validation_table():
    rows = []
    for key, label, fam, folder in METHODS:
        if folder is None or not str(folder).startswith(str(R2)) or not (folder / "thresholds.json").exists():
            continue
        th = json.loads((folder / "thresholds.json").read_text())
        if "cv_by_floor" not in th:
            continue
        row = {"method": key, "label": label, "floor": th["policy"]["precision_floor"],
               "cv_macro_f1": th["cv_by_floor"][str(th["policy"]["precision_floor"])]["macro_f1"],
               **{f"cv_macro_f1_floor_{k}": v["macro_f1"] for k, v in th["cv_by_floor"].items()},
               "trainval_macro_ap": th["trainval_at_thresholds"]["macro"]["ap"],
               "normal_val_flagged": th["false_alarm_rate_normal_val"]}
        if (folder / "lr_log.json").exists():
            row["C"] = json.loads((folder / "lr_log.json").read_text())["C"]
        if (folder / "cv_epochs.json").exists():
            row["epoch"] = json.loads((folder / "cv_epochs.json").read_text())["best_epoch"]
        rows.append(row)
    return pd.DataFrame(rows)


def cost_table():
    rows = []
    for key, label, fam, folder in METHODS:
        if folder is None or not folder.exists():
            continue
        timing = json.loads((folder / "timing.json").read_text()) if (folder / "timing.json").exists() else {}
        t = timing.get("normal_test2") or {}
        row = {"method": key, "label": label, "ms_per_message_normal_test2": t.get("ms_per_message"),
               "scoring_device": t.get("device")}
        if (folder / "lr_log.json").exists():
            lg = json.loads((folder / "lr_log.json").read_text())
            row.update(train_seconds_final=lg["train_seconds"], train_seconds_cross_fitting=lg["cv_seconds"],
                       train_device=lg["machine"])
        elif (folder / "cv_epochs.json").exists() and (folder / "train_log.json").exists():
            lg = json.loads((folder / "train_log.json").read_text())
            cv = json.loads((folder / "cv_epochs.json").read_text())
            row.update(train_seconds_final=lg["train_seconds_total"],
                       train_seconds_cross_fitting=cv["fold_train_seconds"], train_device=lg["device"])
        elif key.startswith("r1_") and (folder / "train_log.json").exists():
            lg = json.loads((folder / "train_log.json").read_text())
            row.update(train_seconds_final=lg["train_seconds_total"], train_device=lg["device"])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGS / name)


def interval_rows(ax, ci_df, metric, keys, xlim=(0, 1), pct=False):
    for yi, key in enumerate(keys):
        r = ci_df[(ci_df.method == key) & (ci_df.metric == metric)]
        if r.empty:
            ax.text(xlim[0] + 0.01 * (xlim[1] - xlim[0]), yi, "no scores (yes/no only)", va="center", fontsize=8,
                    color=MUTED)
            continue
        r = r.iloc[0]
        k = 100 if pct else 1
        hollow = key.startswith("r1_") or key.endswith("_keyword")
        ax.plot([r.ci_low * k, r.ci_high * k], [yi, yi], color=COLOR[FAMILY[key]], lw=2.5, solid_capstyle="round")
        ax.scatter([r.estimate * k], [yi], s=60, color="white" if hollow else COLOR[FAMILY[key]],
                   edgecolor=COLOR[FAMILY[key]], lw=2, zorder=5)
        ax.text(r.ci_high * k + 0.01 * (xlim[1] - xlim[0]), yi, f"{r.estimate * k:.2f}" if not pct
                else f"{r.estimate * k:.1f}%", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(keys)), [LABEL[k] for k in keys])
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", visible=False)


def fig_macro(ci_df, set_name, title_set, fname):
    keys = [k for k in LABEL if k in set(ci_df.method)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 0.42 * len(keys) + 1.4), sharey=True)
    interval_rows(a, ci_df, "macro_f1", keys)
    a.set_title(f"Macro F1 at the frozen thresholds, {title_set}")
    interval_rows(b, ci_df, "macro_ap", keys)
    b.set_title("Macro average precision (ranking)")
    fig.text(0.01, -0.01, "Dots: estimate (hollow = keyword-label or round-1 version); bars: 95% group bootstrap "
             "interval.", fontsize=8.5, color=INK2, ha="left", va="top")
    save(fig, fname)


def fig_ablation(ci_df):
    arms = [("lr_keyword", "lr_app"), ("lora15_keyword", "lora15_app"), ("lora7_keyword", "lora7_app")]
    arms = [a for a in arms if {a[0], a[1]} <= set(ci_df.method)]
    if not arms:
        return
    metrics = ["macro_f1"] + [f"f1_{s}" for s in SETS["test2"]["signals"]]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.1 * len(metrics), 0.55 * len(arms) + 1.5), sharey=True)
    for ax, metric in zip(axes, metrics):
        for yi, (kw, app) in enumerate(arms):
            g = ci_df[ci_df.metric == metric].set_index("method")
            c = COLOR[FAMILY[app]]
            ax.plot([g.loc[kw, "estimate"], g.loc[app, "estimate"]], [yi, yi], color=c, lw=1.5)
            ax.scatter([g.loc[kw, "estimate"]], [yi], s=55, color="white", edgecolor=c, lw=2, zorder=5)
            ax.scatter([g.loc[app, "estimate"]], [yi], s=55, color=c, edgecolor=c, lw=2, zorder=5)
        ax.set_title("Macro F1" if metric == "macro_f1" else SHORT[metric[3:]])
        ax.set_xlim(0, 1)
        ax.set_yticks(range(len(arms)), [LABEL[a[1]].split(",")[0] for a in arms])
        ax.set_ylim(len(arms) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.02, "test2, F1 at the frozen thresholds. Hollow: trained on keyword labels; filled: trained on "
             "app labels. Same folds, threshold policy and test set.", fontsize=8.5, color=INK2, ha="left", va="top")
    save(fig, "figR2_2_label_ablation_test2.png")


def fig_false_alarms(fa):
    keys = list(fa.method)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(keys) + 1.2))
    ci_df = fa.rename(columns={"rate": "estimate"}).assign(metric="fa")
    hi = max(4.0, float(fa.ci_high.max()) * 100 + 1)
    interval_rows(ax, ci_df, "fa", keys, xlim=(0, hi), pct=True)
    ax.axvline(2, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.set_xlabel("share of normal_test2 messages flagged (%)")
    ax.set_title("False alarms on 1,000 unseen normal messages (cap: 2% on normal_val)")
    save(fig, "figR2_3_false_alarms_normal_test2.png")


def fig_floors(val):
    if val.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(val) + 1.2))
    marks = {"0.8": "o", "0.7": "s", "None": "^"}
    for yi, (_, r) in enumerate(val.iterrows()):
        c = COLOR[FAMILY[r.method]]
        for f, mk in marks.items():
            v = r.get(f"cv_macro_f1_floor_{f}")
            if v is None or pd.isna(v):
                continue
            chosen = str(r.floor) == f
            ax.scatter([v], [yi], marker=mk, s=60, color=c if chosen else "white", edgecolor=c, lw=1.8, zorder=5)
    ax.set_yticks(range(len(val)), val.label)
    ax.set_ylim(len(val) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("cross-fitted macro F1 on pool train + val (app labels)")
    ax.set_title("Threshold policy: precision floor 0.80 (circle), 0.70 (square), none (triangle); filled = chosen")
    save(fig, "figR2_4_threshold_policy_cv.png")


def md(df):
    d = df.reset_index(drop=True)
    out = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    for row in d.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else
                                     (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in row) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--validation-only", action="store_true", help="only the tuning summary (no test set is read)")
    args = ap.parse_args()
    style()
    TABLES.mkdir(parents=True, exist_ok=True)
    md_parts, meta = ["# Round 2 results (generated by src/round2_report.py)\n"], {"B": args.B, "seed": args.seed}

    val = validation_table()
    val.to_csv(TABLES / "validation.csv", index=False)
    md_parts += ["## Validation (pool train + val, cross-fitted, app labels)\n", md(val), ""]
    fig_floors(val)
    if args.validation_only:
        print(val.to_string(index=False))
        return

    for set_name, title in [("test2", "test2 (unseen)"), ("test250", "test250 (seen in round 1)")]:
        if not SETS[set_name]["labels"].exists():
            print(f"{SETS[set_name]['labels']} missing: {set_name} skipped")
            continue
        table, per, cis, pairs, m = evaluate(set_name, args.B, args.seed)
        meta[set_name] = m
        if table.empty:
            continue
        tag = "test2" if set_name == "test2" else "test250_seen"
        table.reset_index().to_csv(TABLES / f"comparison_{tag}.csv", index=False)
        per.round(4).to_csv(TABLES / f"per_signal_{tag}.csv", index=False)
        cis.to_csv(TABLES / f"ci_{tag}.csv", index=False)
        pairs.to_csv(TABLES / f"pairs_{tag}.csv", index=False)
        md_parts += [f"## {title}: macro over {', '.join(m['macro_over'])}\n", md(table.reset_index()), "",
                     f"### Paired differences, {title}\n", md(pairs) if not pairs.empty else "(none yet)", ""]
        fig_macro(cis, set_name, title, f"figR2_1_macro_{tag}.png")
        if set_name == "test2":
            fig_ablation(cis)
    if (SPLITS / "normal_test2.csv").exists():
        fa = false_alarms("normal_test2", args.B, args.seed)
        if not fa.empty:
            fa.to_csv(TABLES / "false_alarms_normal_test2.csv", index=False)
            md_parts += ["## False alarms, normal_test2\n", md(fa), ""]
            fig_false_alarms(fa)
    pr = probes(args.B, args.seed)
    if not pr.empty:
        pr.to_csv(TABLES / "probes.csv", index=False)
        md_parts += ["## Probe-only signals: 50 synthetic probes, and firing on real scams\n", md(pr), ""]
    cost = cost_table()
    cost.to_csv(TABLES / "cost.csv", index=False)
    md_parts += ["## Cost\n", md(cost), ""]
    FIGS.mkdir(parents=True, exist_ok=True)
    (FIGS / "tables.md").write_text("\n".join(md_parts), encoding="utf-8")
    (TABLES / "meta.json").write_text(json.dumps(meta, indent=2))
    for s, m in meta.items():
        if isinstance(m, dict) and m.get("skipped_not_scored"):
            print(f"{s}: not scored yet: {', '.join(m['skipped_not_scored'])}")
    print(f"-> {TABLES}, {FIGS}")


if __name__ == "__main__":
    main()
