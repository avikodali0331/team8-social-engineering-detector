"""
Round 2 analyses for the report, on pool train + val only (no test set is read):

  errors    for every round-2 trained method (results/round2/<key>/ with scores_trainval.csv, i.e. out-of-fold
            scores, and thresholds.json): the out-of-fold misses at the frozen thresholds against the app labels,
            with the keyword label next to each, so the report can say how many misses are cells where the
            keyword rules and the apps disagree. -> results/round2/analysis/errors_<key>.csv (one row per missed
            cell) and errors_summary.csv (per method and signal: misses, and the share where the keyword label
            agrees with the method instead of the app label).
  topwords  the round-2 LR models' largest positive word n-gram coefficients per signal, keyword vs app labels,
            and how many of the top 30 look like dates or copyright lines (the era confound: phishing 2015-2022,
            legit email 1992-2008). Needs <folder>/lr_model.joblib (round2_lr.py fit; gitignored).
            -> results/round2/analysis/lr_top_words.csv

Usage (from the project folder, with PYTHONPATH=src):
    python src/round2_analysis.py errors
    python src/round2_analysis.py topwords
"""
import argparse
import json
import re

import joblib
import numpy as np
import pandas as pd

from keyword_rules import SIGNALS as TRAINED
from round2_report import LABEL, R2

OUT = R2 / "analysis"
TRAINED_METHODS = ["lr_keyword", "lr_app", "lora15_keyword", "lora15_app", "lora7_keyword", "lora7_app",
                   "avg_lr_lora15_app"]
ERA = re.compile(r"\b(19|20)\d\d\b|©|copyright|all rights reserved", re.I)


def cmd_errors(args):
    pool = pd.read_csv("data/splits/pool.csv", dtype={"msg_id": str}).set_index("msg_id")
    app = pd.read_csv("data/round2/train_labels_app.csv", dtype={"msg_id": str}).set_index("msg_id")
    kw = pd.read_csv("data/round2/train_labels_keyword.csv", dtype={"msg_id": str}).set_index("msg_id")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for key in TRAINED_METHODS:
        d = R2 / key
        if not (d / "scores_trainval.csv").exists() or not (d / "thresholds.json").exists():
            print(f"{key}: not tuned yet, skipped")
            continue
        sc = pd.read_csv(d / "scores_trainval.csv", dtype={"msg_id": str}).set_index("msg_id")
        th = json.loads((d / "thresholds.json").read_text())["thresholds"]
        rows = []
        for s in TRAINED:
            y = app.loc[sc.index, s]
            m = y.notna()
            pred = (sc[s] >= th[s]).astype(int)
            for kind, sel in [("missed (false negative)", m & (y == 1) & (pred == 0)),
                              ("false alarm (false positive)", m & (y == 0) & (pred == 1))]:
                ids = sc.index[sel]
                for i in ids:
                    rows.append({"signal": s, "error": kind, "msg_id": i, "score": round(float(sc.loc[i, s]), 4),
                                 "threshold": round(th[s], 4), "app_label": int(y[i]),
                                 "keyword_label": int(kw.loc[i, s]),
                                 "source_label": pool.loc[i, "source_label"], "split": pool.loc[i, "split"],
                                 "text": pool.loc[i, "text"]})
                sub = [r for r in rows if r["signal"] == s and r["error"] == kind]
                agree_kw = sum(r["keyword_label"] == (1 - r["app_label"]) for r in sub)
                summary.append({"method": key, "label": LABEL[key], "signal": s, "error": kind, "count": len(sub),
                                "keyword_label_sides_with_method": agree_kw,
                                "share": round(agree_kw / len(sub), 3) if sub else None,
                                "app_labeled_cells": int(m.sum()), "app_positives": int((y == 1).sum())})
        pd.DataFrame(rows).to_csv(OUT / f"errors_{key}.csv", index=False)
        print(f"{key}: {len(rows)} errors (misses + false alarms) -> {OUT / f'errors_{key}.csv'}")
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "errors_summary.csv", index=False)
    if not s.empty:
        print(s.pivot_table(index=["method", "error"], columns="signal", values="count").to_string())


def cmd_topwords(args):
    rows = []
    for key in ["lr_keyword", "lr_app"]:
        path = R2 / key / "lr_model.joblib"
        if not path.exists():
            print(f"{path} not found (run round2_lr.py fit), skipped")
            continue
        model = joblib.load(path)
        vocab = np.array(model["features"].word.get_feature_names_out())
        nw = len(vocab)
        for s in TRAINED:
            coef = model["models"][s].coef_[0][:nw]  # word n-grams come first in the stacked features
            top = np.argsort(-coef)[:args.k]
            for rank, j in enumerate(top, 1):
                rows.append({"model": key, "signal": s, "rank": rank, "ngram": vocab[j],
                             "coef": round(float(coef[j]), 4),
                             "looks_like_era": bool(ERA.search(vocab[j]))})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "lr_top_words.csv", index=False)
    if not df.empty:
        print(df.groupby(["model", "signal"]).looks_like_era.sum().unstack().to_string())
        for (m, s), g in df[df["rank"] <= 10].groupby(["model", "signal"], sort=False):
            print(f"{m:11s} {s:20s} " + ", ".join(g.ngram))
    print(f"-> {OUT / 'lr_top_words.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("errors").set_defaults(fn=cmd_errors)
    p = sub.add_parser("topwords")
    p.add_argument("--k", type=int, default=30)
    p.set_defaults(fn=cmd_topwords)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
