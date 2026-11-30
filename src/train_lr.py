"""
Baseline 2: TF-IDF + one-vs-rest logistic regression (Team 8).

  1. Fit TF-IDF (word 1-2 grams + character 3-5 grams) on the training split.
  2. Train one logistic regression per signal; pick C on validation (mean PR-AUC).
  3. Tune one threshold per signal on validation (keyword labels, or app labels with --val-labels,
     where a blank cell leaves that message out for that signal):
       best F1 with precision >= 0.80 (else best F1, flagged),
       then raise thresholds until <= 2% of held-out normal messages are flagged.
  4. Score once on the keyword-labeled test split and the held-out normal test set.

Training and scoring times go to <out>/lr_timing.json (not lr_results.json, which must be reproducible).

Usage:
    python train_lr.py --splits splits/ --out results/
    python train_lr.py --splits splits/ --out results/ --val-labels data/llm_labels/poolval/consensus.csv
"""
import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, log_loss,
                             precision_recall_fscore_support, precision_score, recall_score)

from keyword_rules import SIGNALS, label_frame

SEED = 8
C_GRID = [0.25, 1, 4, 16]
MIN_PRECISION = 0.80
MAX_FALSE_ALARM = 0.02


class Features:
    """Word and character TF-IDF, fitted on training text only."""

    def __init__(self):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)

    def fit(self, texts):
        self.word.fit(texts)
        self.char.fit(texts)
        return self

    def transform(self, texts):
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()


def load_val_labels(path, msg_ids) -> pd.DataFrame:
    """Labels of the trained signals for msg_ids (in that order) from a CSV with msg_id + signal columns,
    e.g. the app consensus for pool val. A blank cell (the apps disagreed or were unsure) means no label:
    that message is left out for that signal when picking C, thresholds or the LoRA epoch."""
    lab = pd.read_csv(path, dtype={"msg_id": str}).drop_duplicates("msg_id").set_index("msg_id")
    ids = [str(m) for m in msg_ids]
    missing = [m for m in ids if m not in lab.index]
    if missing:
        raise SystemExit(f"{path} has no row for {len(missing)} validation messages, e.g. {missing[:3]}")
    return lab.loc[ids, SIGNALS].apply(pd.to_numeric).reset_index(drop=True)


def labeled(y: pd.Series):
    """Boolean mask of labeled rows and the labels there as ints."""
    m = y.notna().values
    return m, y[m].astype(int).values


def fit_models(X, Y, C):
    return {s: LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED).fit(X, Y[s])
            for s in SIGNALS}


def scores(models, X):
    return pd.DataFrame({s: m.predict_proba(X)[:, 1] for s, m in models.items()})


def best_threshold(y, p):
    """Best F1 with precision >= 0.80; if no threshold reaches it, best F1 overall."""
    best, best_any = None, None
    for t in np.unique(p):
        pred = (p >= t).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        prec = precision_score(y, pred, zero_division=0)
        if best_any is None or f1 > best_any[1]:
            best_any = (t, f1)
        if prec >= MIN_PRECISION and (best is None or f1 > best[1]):
            best = (t, f1)
    return (best[0], True) if best else (best_any[0], False)


def apply_false_alarm_cap(thresholds, normal_scores):
    """Raise the threshold of the signal causing the most normal-message flags
    until at most 2% of normal messages trip any signal."""
    th = dict(thresholds)
    while True:
        hits = pd.DataFrame({s: normal_scores[s] >= th[s] for s in SIGNALS})
        rate = hits.any(axis=1).mean()
        if rate <= MAX_FALSE_ALARM:
            return th, rate
        worst = hits.sum().idxmax()
        above = np.sort(normal_scores[worst][normal_scores[worst] >= th[worst]].values)
        th[worst] = float(above[0]) + 1e-9  # just above the lowest flagged normal score


def predict(sc, th):
    return pd.DataFrame({s: (sc[s] >= th[s]).astype(int) for s in SIGNALS})


def report(Y, P, sc=None):
    out = {}
    for s in SIGNALS:
        p, r, f, _ = precision_recall_fscore_support(Y[s], P[s], average="binary", zero_division=0)
        out[s] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
                  "accuracy": round(accuracy_score(Y[s], P[s]), 3), "positives": int(Y[s].sum())}
        if sc is not None:
            out[s]["pr_auc"] = round(average_precision_score(Y[s], sc[s]), 3)
    y, p = Y[SIGNALS].values, P[SIGNALS].values
    for avg in ["macro", "micro"]:
        out[avg] = {"precision": round(precision_score(y, p, average=avg, zero_division=0), 3),
                    "recall": round(recall_score(y, p, average=avg, zero_division=0), 3),
                    "f1": round(f1_score(y, p, average=avg, zero_division=0), 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", default="pool.csv",
                    help="pool file inside --splits: pool.csv (keyword labels) or pool_llm.csv (LLM consensus)")
    ap.add_argument("--val-labels", type=Path,
                    help="labels for pool val (msg_id + signals, blanks allowed) instead of its keyword labels")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pool = pd.read_csv(args.splits / args.pool)
    tr, va, te = (pool[pool.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
    nv = pd.read_csv(args.splits / "normal_val.csv")
    nt = pd.read_csv(args.splits / "normal_test.csv")

    yva = load_val_labels(args.val_labels, va.msg_id) if args.val_labels else va[SIGNALS]
    t_fit = time.perf_counter()
    feats = Features().fit(tr.text)
    feat_seconds = time.perf_counter() - t_fit
    Xtr, Xva, Xte = feats.transform(tr.text), feats.transform(va.text), feats.transform(te.text)
    Xnv, Xnt = feats.transform(nv.text), feats.transform(nt.text)

    # choose C on validation
    c_search = {}
    for C in C_GRID:
        sc = scores(fit_models(Xtr, tr, C), Xva)
        c_search[C] = float(np.mean([average_precision_score(labeled(yva[s])[1], sc[s][labeled(yva[s])[0]])
                                     for s in SIGNALS]))
    C = max(c_search, key=c_search.get)
    t_final = time.perf_counter()
    models = fit_models(Xtr, tr, C)
    fit_seconds = time.perf_counter() - t_final

    # training vs validation error (log loss per signal)
    sc_tr, sc_va = scores(models, Xtr), scores(models, Xva)
    losses = {s: {"train_log_loss": round(log_loss(tr[s], sc_tr[s], labels=[0, 1]), 4),
                  "val_log_loss": round(log_loss(labeled(yva[s])[1], sc_va[s][labeled(yva[s])[0]], labels=[0, 1]), 4)}
              for s in SIGNALS}

    # thresholds on validation
    th0, met = {}, {}
    for s in SIGNALS:
        m, y = labeled(yva[s])
        th0[s], met[s] = best_threshold(y, sc_va[s].values[m])
    th, fa_val = apply_false_alarm_cap(th0, scores(models, Xnv))

    search_seconds = time.perf_counter() - t_fit

    # one pass on the test sets
    t_pred = time.perf_counter()
    sc_te = scores(models, feats.transform(te.text))
    pred_seconds = time.perf_counter() - t_pred
    P_te = predict(sc_te, th)
    fa_lr = float(predict(scores(models, Xnt), th).any(axis=1).mean())
    rules_nt = label_frame(nt)
    fa_rules = float(rules_nt[SIGNALS].any(axis=1).mean())

    results = {
        "val_labels": Path(args.val_labels).as_posix() if args.val_labels else "keyword",
        "val_labeled_per_signal": {s: int(yva[s].notna().sum()) for s in SIGNALS},
        "C": C, "c_search_val_mean_pr_auc": {str(k): round(v, 4) for k, v in c_search.items()},
        "thresholds": {s: round(float(th[s]), 4) for s in SIGNALS},
        "precision_rule_met_on_val": met,
        "false_alarm_rate_val": round(float(fa_val), 4),
        "losses": losses,
        "test_keyword_split": report(te, P_te, sc_te),
        "false_alarm_rate_normal_test": {"logistic_regression": round(fa_lr, 4), "keyword_rules": round(fa_rules, 4),
                                         "n_messages": len(nt)},
    }
    (args.out / "lr_results.json").write_text(json.dumps(results, indent=2))

    preds = te[["msg_id", "text", "source_label"] + SIGNALS].copy()
    for s in SIGNALS:
        preds[f"lr_{s}"] = P_te[s].values
        preds[f"lr_score_{s}"] = sc_te[s].round(4).values
    preds.to_csv(args.out / "lr_test_predictions.csv", index=False)
    joblib.dump({"features": feats, "models": models, "thresholds": th}, args.out / "lr_model.joblib")
    timing = {"machine": f"{platform.processor() or platform.machine()} (CPU)",
              "train_seconds": round(feat_seconds + fit_seconds, 2),
              "train_seconds_incl_c_search_and_tuning": round(search_seconds, 2),
              "n_train": len(tr), "predict_seconds_pool_test": round(pred_seconds, 3), "n_pool_test": len(te),
              "ms_per_message": round(1000 * pred_seconds / len(te), 3),
              "note": "train = fitting TF-IDF + the 5 logistic regressions at the chosen C; "
                      "predict includes the TF-IDF transform"}
    (args.out / "lr_timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    import train_lr  # run from the module, so the saved model refers to train_lr.Features (loadable elsewhere)
    train_lr.main()
