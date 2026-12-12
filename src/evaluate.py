"""
Results tables (Team 8), from the saved scores and frozen thresholds only (nothing is tuned or rescored here).

Test sets and how each is summarized (macro = mean over the listed signals):
  test250   round 1's test set, final labels (data/labels/test250_final.csv): macro over the 5 trained signals.
            Round-2 methods were built after it was scored, so their numbers here are "test set already seen".
  check60   the 60 human-labeled messages of test250 alone (point estimates): do the app-made labels favor a method?
  test2     round 2's unseen test set: macro over urgency, fake authority, info request (it has 10 gift-offer and
            no too-good-to-be-true positives; gift_offer is reported per signal only).
  normal_test / normal_test2   share of normal messages flagged by any signal (false alarms).
  probes    the 50 synthetic probes, probe-only signals (prompted methods), and how often those signals fire on the
            real messages of test250 and test2 (which have almost none).
95% intervals: groups (group_id; each probe is its own group) drawn with replacement, B resamples, seed 8,
percentile; the same resamples for every method, so differences between methods are paired (pairs.csv).
Also: validation.csv (what tuning chose), cost.csv, errors.csv (held-out misses on the tuning set, with the keyword
label next to the app label), lr_top_words.csv (largest LR coefficients; era words such as years and copyright).
Writes results/tables/*.csv and meta.json.
"""
import re

import numpy as np
import pandas as pd

import experiment
import lr
from common import (LABELS, POOL_APP, PROBE, TRAINED, average_precision, group_weights, interval, load_set, one, prf,
                    read_json, write_json)
from experiment import METHODS, folder, thresholds
from keyword_rules import label_frame

SETS = {"test250": {"labels": LABELS / "test250_final.csv", "macro": TRAINED, "extra": []},
        "test2": {"labels": LABELS / "test2_final.csv", "macro": TRAINED[:3], "extra": ["gift_offer"]}}
PAIRS = [  # (a, b): a - b, on every test set where both are scored
    ("r1_lr", "r1_lora"), ("r1_lr", "rules"), ("r1_lora", "rules"), ("r1_lora", "r1_fewshot"),
    ("r1_fewshot", "r1_zeroshot"), ("r1_lr", "r1_fewshot"),
    ("lr_app", "lr_keyword"), ("lora15_app", "lora15_keyword"), ("lora7_app", "lora7_keyword"),  # labels
    ("lora7_app", "lora15_app"), ("lora7_keyword", "lora15_keyword"), ("zeroshot7", "zeroshot15"),  # model size
    ("lr_keyword", "r1_lr"), ("lora15_keyword", "r1_lora"),  # round 2's setup, same keyword labels
    ("lr_app", "r1_lr"), ("lora15_app", "r1_lora"), ("fewshot15", "r1_fewshot"), ("zeroshot15", "r1_zeroshot"),
    ("avg_lr_lora15_app", "lr_app"), ("avg_lr_lora15_app", "lora15_app"), ("lr_app", "lora15_app"),
    ("lr_app", "rules"), ("lora15_app", "rules"),
]
ERA = re.compile(r"\b(19|20)\d\d\b|©|copyright|all rights reserved", re.I)


def predictions(key, set_name, df):
    """(0/1 predictions, scores or None) for the messages of df at the frozen thresholds; None if not scored."""
    if METHODS[key]["kind"] == "rules":
        return label_frame(df[["text"]])[TRAINED].reset_index(drop=True), None
    path = folder(key) / f"scores_{set_name}.csv"
    if not path.exists() or not (folder(key) / f"thresholds_r{METHODS[key]['round']}.json").exists():
        return None
    sc = pd.read_csv(path, dtype={"msg_id": str}).set_index("msg_id")
    if set(df.msg_id) - set(sc.index):
        raise SystemExit(f"{path} lacks messages of {set_name}")
    sc, th = sc.loc[df.msg_id].reset_index(drop=True), thresholds(key)
    cols = [s for s in th if s in sc]
    return pd.DataFrame({s: (sc[s] >= th[s]).astype(int) for s in cols}), sc[cols]


def labeled_set(set_name, B, seed, subset=None):
    """Per-signal table, macro estimates with intervals, and the resamples (for paired differences)."""
    cfg = SETS[set_name]
    df = load_set(set_name)
    if subset is not None:
        df = df[df.msg_id.isin(subset)].reset_index(drop=True)
    lab = pd.read_csv(cfg["labels"], dtype={"msg_id": str}).set_index("msg_id").loc[df.msg_id].reset_index()
    W = group_weights(df.group_id, B, seed) if B else None
    sigs, shown = cfg["macro"], cfg["macro"] + cfg["extra"]
    per, rows, boot = [], [], {}
    for key in METHODS:
        got = predictions(key, set_name, df)
        if got is None:
            continue
        P, sc = got
        stats = {}
        for s in shown:
            y, p = lab[s].astype(int).values, P[s].values
            pr, rc, f1 = (float(v[0]) for v in prf(y, p, one(len(y))))
            ap = float(average_precision(y, sc[s].values, one(len(y)))[0]) if sc is not None and y.any() else np.nan
            per.append({"method": key, "signal": s, "precision": pr, "recall": rc, "f1": f1, "ap": ap,
                        "positives": int(y.sum()), "flagged": int(p.sum())})
            if W is not None:
                stats[s] = prf(y, p, W) + ((average_precision(y, sc[s].values, W),) if sc is not None else ())
        if W is not None:
            boot[key] = {f"macro_{m}": np.mean([stats[s][i] for s in sigs], axis=0)
                         for i, m in enumerate(["precision", "recall", "f1", "ap"]) if i < len(stats[sigs[0]])}
            boot[key].update({f"f1_{s}": stats[s][2] for s in shown})
    per = pd.DataFrame(per)
    macro = per[per.signal.isin(sigs)].groupby("method", sort=False)[["precision", "recall", "f1", "ap"]].mean()
    for key in macro.index:
        est = {f"macro_{c}": macro.loc[key, c] for c in macro.columns}
        est.update({f"f1_{s}": per[(per.method == key) & (per.signal == s)].f1.iloc[0] for s in shown})
        for metric, value in est.items():
            if pd.isna(value):
                continue
            lo, hi = interval(boot[key][metric]) if key in boot else (np.nan, np.nan)
            rows.append({"set": set_name if subset is None else "check60", "method": key, "metric": metric,
                         "estimate": round(float(value), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    return per.round(4), pd.DataFrame(rows), boot, macro


def pairs(set_name, boot, macro) -> list:
    rows = []
    for a, b in PAIRS:
        if a in boot and b in boot:
            for metric in ["macro_f1", "macro_ap"]:
                if metric in boot[a] and metric in boot[b]:
                    d = boot[a][metric] - boot[b][metric]
                    lo, hi = interval(d)
                    col = metric.split("_", 1)[1]
                    rows.append({"set": set_name, "comparison": f"{a} - {b}", "metric": metric,
                                 "difference": round(float(macro.loc[a, col] - macro.loc[b, col]), 4),
                                 "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                                 "share_resamples_diff_le_0": round(float(np.mean(d[~np.isnan(d)] <= 0)), 4)})
    return rows


def false_alarms(B, seed) -> pd.DataFrame:
    rows = []
    for set_name in ["normal_test", "normal_test2"]:
        df = load_set(set_name)
        W = group_weights(df.group_id, B, seed)
        for key in METHODS:
            got = predictions(key, set_name, df)
            if got is None:
                continue
            flagged = got[0].any(axis=1).astype(float).values
            b = (W @ flagged) / W.sum(axis=1)
            lo, hi = interval(b)
            rows.append({"set": set_name, "method": key, "flagged": int(flagged.sum()), "messages": len(df),
                         "rate": round(flagged.mean(), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                         "share_resamples_above_2pct": round(float(np.mean(b > 0.02)), 4),
                         **{f"flags_{s}": int(got[0][s].sum()) for s in got[0]}})
    return pd.DataFrame(rows)


def probes(B, seed) -> pd.DataFrame:
    pr = load_set("probes")
    W = group_weights(pr.msg_id, B, seed)
    real = {n: load_set(n) for n in ["test250", "test2"]}
    rows = []
    for key, cfg in METHODS.items():
        got = predictions(key, "probes", pr) if cfg["kind"] == "prompt" else None
        if got is None:
            continue
        P, sc = got
        fires = {n: predictions(key, n, d) for n, d in real.items()}
        for s in PROBE:
            y = pr[s].astype(int).values
            f_lo, f_hi = interval(prf(y, P[s].values, W)[2])
            a_lo, a_hi = interval(average_precision(y, sc[s].values, W))
            rows.append({"method": key, "signal": s, "f1": round(float(prf(y, P[s].values, one(len(y)))[2][0]), 4),
                         "f1_ci_low": round(f_lo, 4), "f1_ci_high": round(f_hi, 4),
                         "ap": round(float(average_precision(y, sc[s].values, one(len(y)))[0]), 4),
                         "ap_ci_low": round(a_lo, 4), "ap_ci_high": round(a_hi, 4), "positives": int(y.sum()),
                         "flagged": int(P[s].sum()),
                         **{f"flagged_on_{n}": int(f[0][s].sum()) if f is not None else None
                            for n, f in fires.items()}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- validation, cost, errors

def validation() -> pd.DataFrame:
    rows = []
    for key, cfg in METHODS.items():
        th = read_json(folder(key) / f"thresholds_r{cfg.get('round')}.json") if cfg["kind"] != "rules" else None
        if not th:
            continue
        row = {"method": key, "round": cfg["round"], "tuning_set": th["tuning_set"], "floor": th["precision_floor"],
               **{f"cv_macro_f1_floor_{k}": v["f1"] for k, v in (th["cv_macro_by_floor"] or {}).items()},
               "tuning_macro_f1": th["tuning_set_at_thresholds"]["macro"]["f1"],
               "tuning_macro_ap": th["tuning_set_at_thresholds"]["macro"]["ap"],
               "normal_val_flagged": th["false_alarm_rate_normal_val"]}
        row["C"] = (read_json(folder(key) / "lr_log.json") or {}).get("C")
        row["epoch"] = (read_json(folder(key) / "epochs.json") or {}).get("best_epoch")
        rows.append(row)
    return pd.DataFrame(rows)


def cost() -> pd.DataFrame:
    rows = []
    for key, cfg in METHODS.items():
        if cfg["kind"] == "rules":
            continue
        t = (read_json(folder(key) / "timing.json") or {}).get("test2") or {}
        row = {"method": key, "ms_per_message_test2": t.get("ms_per_message"), "scoring_device": t.get("device")}
        lg, ep = read_json(folder(key) / "lr_log.json"), read_json(folder(key) / "epochs.json")
        refit = read_json(folder(key) / "refit" / "train_log.json")
        if lg:
            row.update(train_seconds_final=lg["train_seconds"], train_seconds_heldout_runs=lg["heldout_seconds"],
                       train_device=lg["machine"])
        elif ep:
            fold0 = read_json(folder(key) / "fold0" / "train_log.json")
            row.update(train_seconds_final=refit["train_seconds_total"] if refit else ep["heldout_train_seconds"],
                       train_seconds_heldout_runs=ep["heldout_train_seconds"], train_device=fold0["device"])
        rows.append(row)
    return pd.DataFrame(rows)


def errors():
    """Held-out errors of the trained methods on their tuning set, against the app labels, with the keyword label
    next to each: how many misses are cells where the rules side with the model?"""
    pool = pd.read_csv("data/splits/pool.csv", dtype={"msg_id": str}).set_index("msg_id")
    app = pd.read_csv(POOL_APP, dtype={"msg_id": str}).set_index("msg_id")
    rows, summary = [], []
    for key, cfg in METHODS.items():
        if cfg["kind"] not in ("lr", "lora", "average"):
            continue
        path = folder(key) / f"scores_{cfg['tune_set']}.csv"
        if not path.exists() or not (folder(key) / f"thresholds_r{cfg['round']}.json").exists():
            continue
        sc, th = pd.read_csv(path, dtype={"msg_id": str}).set_index("msg_id"), thresholds(key)
        for s in TRAINED:
            y, pred = app.loc[sc.index, s], (sc[s] >= th[s]).astype(int)
            for kind, sel in [("missed", (y == 1) & (pred == 0)), ("false alarm", (y == 0) & (pred == 1))]:
                ids = sc.index[sel.values]
                kw = pool.loc[ids, s]
                rows += [{"method": key, "signal": s, "error": kind, "msg_id": i,
                          "score": round(float(sc.loc[i, s]), 4),
                          "threshold": round(th[s], 4), "keyword_label": int(kw[i]),
                          "source_label": pool.loc[i, "source_label"], "text": pool.loc[i, "text"]} for i in ids]
                summary.append({"method": key, "signal": s, "error": kind, "count": len(ids),
                                "keyword_label_sides_with_method": int((kw == int(kind == "false alarm")).sum()),
                                "app_positives": int((y == 1).sum()), "app_labeled": int(y.notna().sum())})
    return pd.DataFrame(rows), pd.DataFrame(summary)


def lr_top_words(k=30) -> pd.DataFrame:
    rows = []
    for key, cfg in METHODS.items():
        if cfg["kind"] != "lr" or not (folder(key) / "lr_log.json").exists():
            continue
        model = lr.load_model(folder(key), cfg)  # refitted if the gitignored joblib is missing
        vocab = model["features"].word.get_feature_names_out()
        for s in TRAINED:
            coef = model["models"][s].coef_[0][:len(vocab)]  # word n-grams come first in the stacked features
            # by the rounded coefficient, ties by n-gram: the last bits of a coefficient differ between machines
            for rank, j in enumerate(np.lexsort((vocab, -coef.round(4)))[:k], 1):
                rows.append({"method": key, "signal": s, "rank": rank, "ngram": vocab[j],
                             "coef": round(float(coef[j]), 4),
                             "looks_like_era": bool(ERA.search(vocab[j]))})
    return pd.DataFrame(rows)


def summary(metrics: pd.DataFrame, fa: pd.DataFrame) -> pd.DataFrame:
    """One row per method: the headline numbers with intervals."""
    def cell(set_name, key, metric):
        r = metrics[(metrics.set == set_name) & (metrics.method == key) & (metrics.metric == metric)]
        return "" if r.empty else f"{r.estimate.iloc[0]:.3f} [{r.ci_low.iloc[0]:.3f}, {r.ci_high.iloc[0]:.3f}]"

    rows = []
    for key, cfg in METHODS.items():
        row = {"method": key, "label": cfg["label"], "round": cfg.get("round", "")}
        for set_name in ["test250", "test2"]:
            row[f"{set_name}_macro_f1"] = cell(set_name, key, "macro_f1")
            row[f"{set_name}_macro_ap"] = cell(set_name, key, "macro_ap")
        for set_name in ["normal_test", "normal_test2"]:
            r = fa[(fa.set == set_name) & (fa.method == key)] if not fa.empty else fa
            row[f"{set_name}_flagged"] = "" if r.empty else (f"{r.rate.iloc[0]:.3f} [{r.ci_low.iloc[0]:.3f}, "
                                                             f"{r.ci_high.iloc[0]:.3f}]")
        rows.append(row)
    return pd.DataFrame(rows)


def main(results=experiment.RESULTS, B=5000, seed=8):
    experiment.RESULTS = results
    out = results / "tables"
    out.mkdir(parents=True, exist_ok=True)
    metrics, per_all, pair_rows, meta = [], [], [], {"B": B, "seed": seed, "unit": "group_id"}
    for set_name in SETS:
        if not SETS[set_name]["labels"].exists():
            continue
        per, rows, boot, macro = labeled_set(set_name, B, seed)
        per_all.append(per.assign(set=set_name))
        metrics.append(rows)
        pair_rows += pairs(set_name, boot, macro)
        meta[set_name] = {"macro_over": SETS[set_name]["macro"], "methods": list(macro.index)}
    check = pd.read_csv("annotation/check60_final.csv", dtype={"msg_id": str}).msg_id
    per, rows, _, _ = labeled_set("test250", 0, seed, subset=set(check))
    metrics.append(rows)
    metrics = pd.concat(metrics, ignore_index=True)
    fa = false_alarms(B, seed)
    tables = {"summary": summary(metrics, fa), "metrics": metrics, "per_signal": pd.concat(per_all, ignore_index=True),
              "pairs": pd.DataFrame(pair_rows), "false_alarms": fa, "probes": probes(B, seed),
              "validation": validation(), "cost": cost(), "lr_top_words": lr_top_words()}
    tables["errors"], tables["errors_summary"] = errors()
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    write_json(out / "meta.json", meta)
    print(tables["summary"].to_string(index=False))
    print(f"tables -> {out}")
