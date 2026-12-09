r"""
Round 2: TF-IDF + one-vs-rest logistic regression (round 1's baseline 2, src/train_lr.py) trained on pool
train + val with either label set, C and thresholds by cross-fitting (src/round2_tune.py).

  fit    --labels data/round2/train_labels_{keyword,app}.csv
         1. For each fold k of data/round2/folds.csv: TF-IDF fitted on the other 4 folds' text, one
            regression per signal and C in the grid on the labeled cells of those folds (a blank cell leaves
            the message out for that signal), scores of fold k -> out-of-fold scores.
         2. C (grid 0.0625-64) = best mean average precision of the out-of-fold scores against the app labels
            (tuning labels for both arms), as round 1 did on pool val. Its out-of-fold scores ->
            <out>/scores_trainval.csv.
         3. Refit on all 1,799 with that C -> <out>/lr_model.joblib (gitignored; fit is deterministic) and
            <out>/scores_normal_val.csv. Log (C search, train vs out-of-fold log loss, times): <out>/lr_log.json.
         Then: python src/round2_tune.py tune --out <out>
  score  scores sets with the refit model (test sets only after tune): <out>/scores_<set>.csv
  score-r1  the frozen round-1 model (results/lr_model.joblib) on new sets, with its own thresholds, into
         its own folder (e.g. results/round2/r1_lr), so round 1's LR can be compared on test2.

Usage (from the project folder, with PYTHONPATH=src):
    python src/round2_lr.py fit --labels data/round2/train_labels_app.csv --out results/round2/lr_app
    python src/round2_tune.py tune --out results/round2/lr_app
    python src/round2_lr.py score --out results/round2/lr_app --sets test2 normal_test2 test250
    python src/round2_lr.py score-r1 --model results/lr_model.joblib --out results/round2/r1_lr \
        --sets test2 normal_test2
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss

from keyword_rules import SIGNALS as TRAINED
from qwen_prompt import TEST_SETS, load_set, record_timing, scored_test_sets
from round2_tune import FOLDS, LABELS
from train_lr import SEED, Features

DIGITS = 6
# round 1's grid (0.25-16) plus one step at each end: on train + val the cross-fitted choice hit both ends
C_GRID = [0.0625, 0.25, 1, 4, 16, 64]
MACHINE = f"{platform.processor() or platform.machine()} (CPU)"


def read_labels(path: Path, msg_ids) -> pd.DataFrame:
    lab = pd.read_csv(path, dtype={"msg_id": str}).set_index("msg_id")
    missing = set(msg_ids) - set(lab.index)
    if missing:
        sys.exit(f"{path} has no row for {len(missing)} messages, e.g. {sorted(missing)[:3]}")
    return lab.loc[list(msg_ids), TRAINED].apply(pd.to_numeric).reset_index(drop=True)


def fit_signal(X, y, C):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED).fit(X, y)


def fit_all(X, Y, rows, C):
    """One regression per signal on rows (mask) where that signal has a label."""
    models = {}
    for s in TRAINED:
        m = rows & Y[s].notna().values
        models[s] = fit_signal(X[m], Y[s].values[m].astype(int), C)
    return models


def proba(models, X):
    return pd.DataFrame({s: m.predict_proba(X)[:, 1] for s, m in models.items()})


def write_scores(path, msg_ids, sc):
    out = pd.DataFrame({"msg_id": list(msg_ids)})
    for s in sc:
        out[s] = np.round(sc[s].values, DIGITS)
    out.to_csv(path, index=False)


def mean_ap(tune, sc):
    aps = []
    for s in TRAINED:
        m = tune[s].notna().values
        aps.append(average_precision_score(tune[s].values[m].astype(int), sc[s].values[m]))
    return float(np.mean(aps))


def cmd_fit(args):
    done = scored_test_sets(args.out)
    if done:
        sys.exit(f"{args.out} already has test scores {done}; refitting now would tune on test.")
    args.out.mkdir(parents=True, exist_ok=True)
    tv = load_set("trainval", args.splits, None)
    ids = tv.msg_id.astype(str)
    Y = read_labels(args.labels, ids)          # training labels (this arm)
    T = read_labels(args.tune_labels, ids)     # tuning labels (app labels, both arms)
    fold = pd.read_csv(args.folds, dtype={"msg_id": str}).set_index("msg_id").loc[ids, "fold"].values
    texts = tv.text.values

    t0 = time.perf_counter()
    oof = {C: pd.DataFrame(index=range(len(tv)), columns=TRAINED, dtype=float) for C in C_GRID}
    for k in sorted(set(fold)):
        tr, te = fold != k, fold == k
        feats = Features().fit(texts[tr])
        X, Xte = feats.transform(texts), feats.transform(texts[te])  # fit_all picks the training rows (tr)
        for C in C_GRID:
            sc = proba(fit_all(X, Y, tr, C), Xte)
            oof[C].loc[te, TRAINED] = sc.values
    for C in C_GRID:  # the tuning step reads rounded scores; choose C on the same
        oof[C] = oof[C].round(DIGITS)
    c_search = {C: mean_ap(T, oof[C]) for C in C_GRID}
    C = max(c_search, key=c_search.get)
    cv_seconds = time.perf_counter() - t0
    write_scores(args.out / "scores_trainval.csv", ids, oof[C])

    t1 = time.perf_counter()
    feats = Features().fit(texts)
    X = feats.transform(texts)
    models = fit_all(X, Y, np.ones(len(tv), bool), C)
    fit_seconds = time.perf_counter() - t1
    joblib.dump({"features": feats, "models": models, "C": C, "labels": args.labels.as_posix()},
                args.out / "lr_model.joblib")
    nv = load_set("normal_val", args.splits, None)
    t2 = time.perf_counter()
    write_scores(args.out / "scores_normal_val.csv", nv.msg_id, proba(models, feats.transform(nv.text)))
    record_timing(args.out, "normal_val", len(nv), len(nv), time.perf_counter() - t2, MACHINE)

    insample = proba(models, X)
    losses = {}
    for s in TRAINED:
        m, mt = Y[s].notna().values, T[s].notna().values
        losses[s] = {"train_log_loss": round(log_loss(Y[s].values[m].astype(int), insample[s].values[m],
                                                      labels=[0, 1]), 4),
                     "oof_log_loss": round(log_loss(T[s].values[mt].astype(int),
                                                    oof[C][s].values[mt].clip(1e-7, 1 - 1e-7), labels=[0, 1]), 4)}
    log = {"labels": args.labels.as_posix(), "tuning_labels": args.tune_labels.as_posix(),
           "folds": args.folds.as_posix(), "n_trainval": len(tv),
           "train_labeled_per_signal": {s: int(Y[s].notna().sum()) for s in TRAINED},
           "train_positives": {s: int((Y[s] == 1).sum()) for s in TRAINED},
           "C": C, "c_search_oof_mean_ap": {str(k): round(v, 4) for k, v in c_search.items()},
           "losses": losses,
           "loss_note": "train = refit model on its own training labels; oof = out-of-fold scores vs app labels",
           "machine": MACHINE, "cv_seconds": round(cv_seconds, 1), "train_seconds": round(fit_seconds, 2)}
    (args.out / "lr_log.json").write_text(json.dumps(log, indent=2))
    print(f"{args.out}: C {C} (out-of-fold mean AP " + ", ".join(f"{k}: {v:.4f}" for k, v in c_search.items())
          + f"); refit in {fit_seconds:.1f}s")


def score_sets(model, out: Path, sets, splits, probes, force):
    for name in sets:
        path = out / f"scores_{name}.csv"
        if path.exists() and not force:
            print(f"{path} exists, skipping (--force to redo)")
            continue
        df = load_set(name, splits, probes)
        t0 = time.perf_counter()
        sc = proba(model["models"], model["features"].transform(df.text))
        secs = time.perf_counter() - t0
        write_scores(path, df.msg_id, sc)
        record_timing(out, name, len(df), len(df), secs, MACHINE)
        print(f"{name}: {len(df)} messages -> {path}")


def cmd_score(args):
    tests = [s for s in args.sets if s in TEST_SETS]
    if tests and not (args.out / "thresholds.json").exists():
        sys.exit(f"Run round2_tune.py tune --out {args.out} before scoring test sets {tests}.")
    model = args.out / "lr_model.joblib"
    if not model.exists():
        sys.exit(f"{model} not found: rerun fit (deterministic, same model)")
    score_sets(joblib.load(model), args.out, args.sets, args.splits, args.probes, args.force)


def cmd_score_r1(args):
    model = joblib.load(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    th = args.out / "thresholds.json"
    frozen = {s: float(v) for s, v in model["thresholds"].items()}
    if th.exists() and json.loads(th.read_text())["thresholds"] != frozen:
        sys.exit(f"{th} holds other thresholds than {args.model}")
    th.write_text(json.dumps({"thresholds": frozen, "source": args.model.as_posix(),
                              "note": "round-1 LR (train_lr.py), frozen; tuned on pool val app labels"}, indent=2))
    score_sets(model, args.out, args.sets, args.splits, args.probes, args.force)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--splits", type=Path, default=Path("data/splits"))
    common.add_argument("--probes", type=Path, default=Path("data/probes/probes.csv"))
    p = sub.add_parser("fit", parents=[common])
    p.add_argument("--labels", type=Path, required=True, help="training labels: data/round2/train_labels_*.csv")
    p.add_argument("--tune-labels", type=Path, default=LABELS)
    p.add_argument("--folds", type=Path, default=FOLDS)
    p.set_defaults(fn=cmd_fit)
    for name, fn in [("score", cmd_score), ("score-r1", cmd_score_r1)]:
        p = sub.add_parser(name, parents=[common])
        p.add_argument("--sets", nargs="+", required=True)
        p.add_argument("--force", action="store_true")
        if name == "score-r1":
            p.add_argument("--model", type=Path, default=Path("results/lr_model.joblib"))
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()  # the saved model pickles train_lr.Features, so it loads anywhere src is on the path
