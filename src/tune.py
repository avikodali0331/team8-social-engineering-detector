"""
The threshold policy, the same for every score-based method (Team 8). Tuning data: a method's held-out scores
(LR, LoRA) or plain scores (prompted methods) on its tuning set, against the app labels (data/labels/pool_app.csv;
a blank cell leaves that message out for that signal), plus its scores on normal_val.

  1. trained signals: the threshold with the best F1 among those with precision >= the floor (if none reaches the
     floor: the best F1); probe-only signals (no labels): where Yes is as likely as No (0.5, or 0 for log-odds).
  2. the 2% cap: raise the threshold of the signal that flags the most normal_val messages until at most 2% of
     normal_val trips any signal.
  Round 1: tuning set = the 200 pool val messages, floor fixed at 0.80.
  Round 2: tuning set = pool train + val (1,799), floor 0.80, 0.70 or none, chosen by cross-fitting: thresholds set
           on 4 folds (steps 1-2) are applied to the 5th; the floor with the best pooled held-out macro F1 wins
           (ties: the higher floor). The thresholds are then set on all 1,799 with that floor.
Few-shot examples are pool train messages, so each is left out of tuning for its own signal.
Writes <folder>/thresholds_r<round>.json. Refuses to retune once a test set is scored in the folder.
"""
import numpy as np
import pandas as pd

from common import (POOL_APP, PROBE, SIGNALS, SPLITS, TRAINED, average_precision, best_threshold, false_alarm_cap,
                    one, prf, read_json, read_labels, write_json)

FLOORS = {1: [0.80], 2: [0.80, 0.70, None]}  # in order of preference on ties
TEST_SETS = ["test250", "normal_test", "test2", "normal_test2", "probes"]


def set_thresholds(sc, lab, rows, signals, floor, normal, start):
    """Thresholds from the messages in `rows` (mask), then the 2% cap on normal_val."""
    th, met = {}, {}
    for s in signals:
        if s in TRAINED:
            m = rows & lab[s].notna().values
            th[s], met[s] = best_threshold(lab[s].values[m].astype(int), sc[s].values[m], floor)
        else:
            th[s], met[s] = start, None
    th, fa = false_alarm_cap(th, normal, signals)
    return th, met, fa


def metrics(sc, lab, pred, signals) -> dict:
    """P / R / F1 / AP per trained signal over its labeled cells, and their macro averages."""
    out = {}
    for s in signals:
        m = lab[s].notna().values
        y = lab[s].values[m].astype(int)
        p, r, f = (float(v[0]) for v in prf(y, pred[s][m], one(m.sum())))
        ap = float(average_precision(y, sc[s].values[m], one(m.sum()))[0]) if y.any() else None
        out[s] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "ap": ap and round(ap, 4)}
    out["macro"] = {k: round(float(np.mean([out[s][k] for s in signals])), 4) for k in ["precision", "recall", "f1"]}
    aps = [out[s]["ap"] for s in signals if out[s]["ap"] is not None]
    out["macro"]["ap"] = round(float(np.mean(aps)), 4) if aps else None
    return out


def exclude_examples(folder, sc, lab) -> dict:
    """Blank the tuning label of each few-shot example for its own signal."""
    saved = read_json(folder / "fewshot_examples.json")
    if not saved:
        return {}
    texts = pd.read_csv(SPLITS / "pool.csv", dtype={"msg_id": str}).set_index("msg_id").loc[sc.msg_id, "text"]
    key = texts.map(lambda t: " ".join(str(t).lower().split())).values
    out = {}
    for s, rows in saved["examples"].items():
        if s in TRAINED:
            hit = np.isin(key, [" ".join(str(t).lower().split()) for t, _ in rows])
            lab.loc[hit, s] = np.nan
            out[s] = int(hit.sum())
    return out


def tune(folder, rnd: int, tune_set: str, log_odds: bool = False):
    path = folder / f"thresholds_r{rnd}.json"
    tested = [s for s in TEST_SETS if (folder / f"scores_{s}.csv").exists()]
    if path.exists() and tested:
        raise SystemExit(f"{path} is frozen: test sets {tested} were scored with it.")
    sc = pd.read_csv(folder / f"scores_{tune_set}.csv", dtype={"msg_id": str})
    normal = pd.read_csv(folder / "scores_normal_val.csv", dtype={"msg_id": str})
    lab = read_labels(POOL_APP, sc.msg_id)
    excluded = exclude_examples(folder, sc, lab)
    signals = [s for s in SIGNALS if s in sc.columns]
    trained = [s for s in TRAINED if s in signals]
    start = 0.0 if log_odds else 0.5

    cv = {}
    if len(FLOORS[rnd]) > 1:
        fold = pd.read_csv(SPLITS / "pool.csv", dtype={"msg_id": str}).set_index("msg_id").loc[sc.msg_id, "fold"].values
        for floor in FLOORS[rnd]:
            pred = {s: np.zeros(len(sc), bool) for s in signals}
            for k in sorted(set(fold)):
                th, _, _ = set_thresholds(sc, lab, fold != k, signals, floor, normal, start)
                for s in signals:
                    pred[s][fold == k] = sc[s].values[fold == k] >= th[s]
            cv[str(floor)] = metrics(sc, lab, pred, trained)["macro"]
        floor = max(FLOORS[rnd], key=lambda f: (cv[str(f)]["f1"], -FLOORS[rnd].index(f)))
    else:
        floor = FLOORS[rnd][0]

    th, met, fa = set_thresholds(sc, lab, np.ones(len(sc), bool), signals, floor, normal, start)
    pred = {s: sc[s].values >= th[s] for s in signals}
    write_json(path, {
        "thresholds": {s: float(v) for s, v in th.items()},  # unrounded: a capped threshold is a score + 1e-9
        "precision_floor": floor, "cv_macro_by_floor": cv or None,
        "precision_rule_met": met, "false_alarm_rate_normal_val": round(fa, 4),
        "tuning_set": tune_set, "score_scale": "log_odds" if log_odds else "probability",
        "labeled_per_signal": {s: int(lab[s].notna().sum()) for s in trained},
        "excluded_fewshot_examples": excluded or None,
        "probe_only_start": start if any(s in PROBE for s in signals) else None,
        "tuning_set_at_thresholds": metrics(sc, lab, pred, trained),
        "note": "tuning_set_at_thresholds is in-sample for the thresholds (round 2: the scores are out-of-fold for "
                "the model); cv_macro_by_floor holds round 2's held-out estimate"})
    print(f"{path}: floor {floor}, normal_val flagged {fa:.3f}; "
          + ", ".join(f"{s[:5]} {v:.3f}" for s, v in th.items()))
