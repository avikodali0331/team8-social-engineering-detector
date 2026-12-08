"""
Round 2: training labels and cross-fitting folds for the pool's train + val messages (1,799).

Two label sets for the same messages, so the training labels are the only thing that differs between the
keyword and app arms of a method:
  data/round2/train_labels_keyword.csv  the rules-v2 keyword labels in pool.csv (round 1's training labels)
  data/round2/train_labels_app.csv      app labels where they exist:
      pool train phishing / spam / legit (1,200): the app consensus of data/llm_labels/pooltrain, except
          the 25 pool val messages added there as a batch-size check, which are not pool train messages;
      pool val (200): the app consensus of data/llm_labels/poolval;
      pool train chat / ham (399): keyword labels (not app-labeled; the rules flag 1 of them);
  A blank cell (the apps disagreed or one was unsure) stays blank: training leaves that message out for that
  signal (masked loss), and so does tuning. label_source says where each row's labels come from.
  train_labels_app.csv is also every round-2 method's tuning labels (C, epoch, thresholds), for both arms.
  Both files: msg_id, split, source_label, group_id, the 8 signals (probe-only: app labels, blank for
  keyword-labeled rows), label_source.

  data/round2/folds.csv  msg_id, group_id, source_label, split, fold (0-4): 5 folds over train + val,
      grouped by group_id (a group never spans two folds), stratified by source, seed 8. Each trained
      method is fitted 5 times on 4 folds and scores the 5th, so every message gets an out-of-fold score.
  data/round2/summary.json  counts per label set and fold.

Usage (from the project folder, with PYTHONPATH=src; refuses to overwrite without --force):
    python src/round2_labels.py
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from build_splits import SEED
from llm_label import SIGNALS, TRAINED

OUT = Path("data/round2")
N_FOLDS = 5
APP_SOURCES = ["phishing", "spam", "legit_email"]


def load_consensus(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"msg_id": str}).drop_duplicates("msg_id").set_index("msg_id")
    return df[SIGNALS].apply(pd.to_numeric)


def build(pool: pd.DataFrame, pooltrain: Path, poolval: Path):
    tv = pool[pool.split.isin(["train", "val"])].reset_index(drop=True)
    base = tv[["msg_id", "split", "source_label", "group_id"]].copy()

    kw = base.copy()
    for s in SIGNALS:
        kw[s] = tv[s] if s in TRAINED else pd.NA
    kw["label_source"] = "keyword"

    check_ids = set(json.loads((pooltrain / "check_msg_ids.json").read_text())["msg_ids"])
    pt = load_consensus(pooltrain / "consensus.csv")
    pt = pt[~pt.index.isin(check_ids)]
    pv = load_consensus(poolval / "consensus.csv")

    app = base.copy()
    for s in SIGNALS:
        app[s] = pd.Series(pd.NA, index=app.index, dtype="Float64")
    app["label_source"] = ""
    is_val = app.split == "val"
    is_pt = (app.split == "train") & app.source_label.isin(APP_SOURCES)
    is_kw = (app.split == "train") & ~app.source_label.isin(APP_SOURCES)
    problems = []
    if set(app.msg_id[is_val]) != set(pv.index):
        problems.append("poolval consensus doesn't cover exactly the 200 pool val messages")
    if set(app.msg_id[is_pt]) != set(pt.index):
        problems.append(f"pooltrain consensus (check set dropped) has {len(pt)} rows; pool train has "
                        f"{int(is_pt.sum())} phishing/spam/legit messages")
    if problems:
        sys.exit("Not built:\n  " + "\n  ".join(problems))
    for mask, src, name in [(is_val, pv, "app_poolval"), (is_pt, pt, "app_pooltrain")]:
        ids = app.msg_id[mask]
        for s in SIGNALS:
            app.loc[mask, s] = src.loc[ids, s].values
        app.loc[mask, "label_source"] = name
    for s in TRAINED:
        app.loc[is_kw, s] = tv.loc[is_kw, s].values
    app.loc[is_kw, "label_source"] = "keyword"
    return kw, app


def make_folds(base: pd.DataFrame) -> pd.Series:
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold = pd.Series(-1, index=base.index)
    for k, (_, te) in enumerate(cv.split(base, base.source_label, base.group_id)):
        fold.iloc[te] = k
    return fold


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, default=Path("data/splits/pool.csv"))
    ap.add_argument("--pooltrain", type=Path, default=Path("data/llm_labels/pooltrain"))
    ap.add_argument("--poolval", type=Path, default=Path("data/llm_labels/poolval"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    paths = [args.out / n for n in ["train_labels_keyword.csv", "train_labels_app.csv", "folds.csv"]]
    if any(p.exists() for p in paths) and not args.force:
        sys.exit(f"{args.out} already has the round-2 label files (results depend on them); --force to rebuild")

    pool = pd.read_csv(args.pool, dtype={"msg_id": str})
    kw, app = build(pool, args.pooltrain, args.poolval)
    folds = kw[["msg_id", "group_id", "source_label", "split"]].copy()
    folds["fold"] = make_folds(folds).values
    assert (folds.fold >= 0).all()
    assert folds.groupby("group_id").fold.nunique().max() == 1, "a group spans two folds"

    args.out.mkdir(parents=True, exist_ok=True)
    kw.to_csv(paths[0], index=False)
    app.to_csv(paths[1], index=False)
    folds.to_csv(paths[2], index=False)

    def counts(df):
        return {s: {"labeled": int(df[s].notna().sum()), "positives": int((df[s] == 1).sum())} for s in SIGNALS}

    both = app[TRAINED].notna() & kw[TRAINED].notna()
    summary = {
        "messages": len(kw), "seed": SEED, "folds": N_FOLDS,
        "keyword": counts(kw), "app": counts(app),
        "app_label_source": app.label_source.value_counts().to_dict(),
        "cells_where_app_and_keyword_differ": {s: int((app[s][both[s]] != kw[s][both[s]]).sum()) for s in TRAINED},
        "fold_sizes": folds.fold.value_counts().sort_index().to_dict(),
        "fold_by_source": folds.groupby(["fold", "source_label"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "fold_app_positives": {int(k): {s: int((app.loc[folds.fold == k, s] == 1).sum()) for s in TRAINED}
                               for k in range(N_FOLDS)},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["messages", "app_label_source", "cells_where_app_and_keyword_differ",
                                              "fold_sizes", "fold_app_positives"]}, indent=2))
    print(pd.DataFrame({"keyword_pos": {s: summary["keyword"][s]["positives"] for s in TRAINED},
                        "app_labeled": {s: summary["app"][s]["labeled"] for s in TRAINED},
                        "app_pos": {s: summary["app"][s]["positives"] for s in TRAINED}}).to_string())
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
