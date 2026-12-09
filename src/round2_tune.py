r"""
Round 2: thresholds by cross-fitting over pool train + val (1,799 messages), for every round-2 method.

Every method has one score per message of train + val that was not fitted on that message:
  trained methods (LR, LoRA): out-of-fold scores (5 group folds, data/round2/folds.csv; the model that
      scores fold k was trained on the other 4);
  prompted methods (zero-shot, few-shot): their scores (nothing is trained; few-shot examples are pool
      train messages, so with --exclude-examples each example is left out for its own signal).
These are <out>/scores_trainval.csv. The labels are the app labels (data/round2/train_labels_app.csv) for
every method and both training-label arms; a blank cell leaves that message out for that signal.

Subcommands
  pick-epoch  LoRA: joins <out>/fold{k}/heldout_epoch{e}.csv into out-of-fold scores for each epoch, keeps
              the epoch with the best macro average precision (5 trained signals), writes
              <out>/scores_trainval.csv and <out>/cv_epochs.json.
  tune        the threshold policy, then the thresholds (<out>/thresholds.json, read by qwen_prompt.py
              evaluate and src/round2_report.py):
                1. policy: precision floor 0.80 (round 1), 0.70, or none. For each, thresholds are set on 4
                   folds' scores (best F1 with precision >= floor, else best F1; probe-only signals start at
                   0.5, or 0 for log-odds scores), raised until <= 2% of normal_val is flagged, and applied
                   to the 5th fold; the floor with the best macro F1 over the pooled held-out predictions wins
                   (ties: the higher floor).
                2. thresholds: the same steps on all 1,799 messages with that floor.
              normal_val is scored by the method's final model (trained methods: refit on all 1,799).
              Refuses once a test set is scored in <out>.
  average     the LR + LoRA average: mean of two methods' trained-signal scores, per set (trainval and
              normal_val first, then tune, then the test sets).

Usage (from the project folder, with PYTHONPATH=src):
    python src/round2_tune.py pick-epoch --out results/round2/lora15_app
    python src/round2_tune.py tune --out results/round2/lora15_app
    python src/round2_tune.py tune --out results/round2/fewshot15 \
        --exclude-examples results/round2/fewshot15/fewshot_examples.json
    python src/round2_tune.py average --inputs results/round2/lr_app results/round2/lora15_app \
        --out results/round2/avg_lr_lora15_app --sets trainval normal_val
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from keyword_rules import SIGNALS as TRAINED
from qwen_prompt import ALL_SIGNALS, TEST_SETS, probe_start, score_scale, scored_test_sets
from train_lr import apply_false_alarm_cap

LABELS = Path("data/round2/train_labels_app.csv")
FOLDS = Path("data/round2/folds.csv")
FLOORS = [0.80, 0.70, None]  # in order of preference on ties


# ---------------------------------------------------------------- thresholds

def best_threshold(y, p, floor):
    """Best F1 over the thresholds t in the scores (flag p >= t) with precision >= floor; if no threshold
    reaches the floor, best F1 overall. Ties go to the lowest threshold. Same result as train_lr.best_threshold
    (round 1, floor 0.80), vectorized. Returns (threshold, floor met: True/False, or None without a floor)."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    u = np.unique(p)
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    tp = len(pos) - np.searchsorted(pos, u, side="left")
    fp = len(neg) - np.searchsorted(neg, u, side="left")
    fn = len(pos) - tp
    prec = tp / np.maximum(tp + fp, 1)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    if floor is None:
        return float(u[np.argmax(f1)]), None
    ok = prec >= floor
    if ok.any():
        return float(u[np.flatnonzero(ok)[np.argmax(f1[ok])]]), True
    return float(u[np.argmax(f1)]), False


def set_thresholds(sc, lab, rows, signals, floor, normal, start=0.5):
    """Thresholds from the messages in `rows` (boolean mask), then the 2% cap on normal_val."""
    th, met = {}, {}
    for s in signals:
        if s in TRAINED:
            m = rows & lab[s].notna().values
            th[s], met[s] = best_threshold(lab[s].values[m].astype(int), sc[s].values[m], floor)
        else:
            th[s], met[s] = start, None  # probe-only: Yes as likely as No (0 for log-odds scores)
    th, fa = apply_false_alarm_cap(th, normal, signals)
    return th, met, fa


def prf(y, pred):
    tp, fp, fn = int((y & pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "positives": int(y.sum()),
            "flagged": int(pred.sum())}


def metrics(sc, lab, pred, trained):
    """P/R/F1 per trained signal over the labeled cells, macro, and AP of the scores."""
    out = {}
    for s in trained:
        m = lab[s].notna().values
        y = lab[s].values[m].astype(int).astype(bool)
        out[s] = prf(y, pred[s][m])
        out[s]["ap"] = round(float(average_precision_score(y, sc[s].values[m])), 4) if y.any() else None
    out["macro"] = {k: round(float(np.mean([out[s][k] for s in trained])), 4) for k in ["precision", "recall", "f1"]}
    aps = [out[s]["ap"] for s in trained if out[s]["ap"] is not None]
    out["macro"]["ap"] = round(float(np.mean(aps)), 4) if aps else None
    return out


def load_tuning(out: Path, labels_path: Path, folds_path: Path, exclude: Path = None):
    sc = pd.read_csv(out / "scores_trainval.csv", dtype={"msg_id": str})
    normal = pd.read_csv(out / "scores_normal_val.csv", dtype={"msg_id": str})
    lab = pd.read_csv(labels_path, dtype={"msg_id": str}).set_index("msg_id")
    folds = pd.read_csv(folds_path, dtype={"msg_id": str}).set_index("msg_id")
    missing = set(sc.msg_id) - set(lab.index)
    if missing:
        sys.exit(f"{labels_path} has no labels for {len(missing)} scored messages, e.g. {sorted(missing)[:3]}")
    lab = lab.loc[sc.msg_id].reset_index()
    fold = folds.loc[sc.msg_id, "fold"].values
    excluded = {}
    if exclude:
        ex = json.loads(exclude.read_text(encoding="utf-8"))["examples"]
        pool = pd.read_csv("data/splits/pool.csv", dtype={"msg_id": str}).set_index("msg_id")
        key = pool.loc[sc.msg_id, "text"].map(norm_text).values
        for s, rows in ex.items():
            if s in lab:
                hit = np.isin(key, [norm_text(t) for t, _ in rows])
                lab.loc[hit, s] = np.nan
                excluded[s] = int(hit.sum())
    return sc, normal, lab, fold, excluded


def norm_text(t) -> str:
    return " ".join(str(t).lower().split())


def cmd_tune(args):
    done = scored_test_sets(args.out)
    if done and (args.out / "thresholds.json").exists():
        sys.exit(f"Thresholds in {args.out} are frozen: test sets {done} were already scored with them.")
    sc, normal, lab, fold, excluded = load_tuning(args.out, args.labels, args.folds, args.exclude_examples)
    signals = [s for s in ALL_SIGNALS if s in sc.columns]
    trained = [s for s in TRAINED if s in signals]
    k_all = sorted(set(fold))
    start = probe_start(args.out)

    cv = {}
    for floor in FLOORS:
        pred = {s: np.zeros(len(sc), bool) for s in signals}
        per_fold = []
        for k in k_all:
            th, _, fa = set_thresholds(sc, lab, fold != k, signals, floor, normal, start)
            for s in signals:
                pred[s][fold == k] = sc[s].values[fold == k] >= th[s]
            per_fold.append({"fold": int(k), "false_alarm_rate_normal_val": round(fa, 4),
                             "thresholds": {s: round(v, 6) for s, v in th.items()}})
        m = metrics(sc, lab, pred, trained)
        cv[str(floor)] = {"macro_f1": m["macro"]["f1"], "macro_precision": m["macro"]["precision"],
                          "macro_recall": m["macro"]["recall"], "per_signal_f1": {s: m[s]["f1"] for s in trained},
                          "folds": per_fold}
    floor = max(FLOORS, key=lambda f: (cv[str(f)]["macro_f1"], -FLOORS.index(f)))

    th, met, fa = set_thresholds(sc, lab, np.ones(len(sc), bool), signals, floor, normal, start)
    pred = {s: sc[s].values >= th[s] for s in signals}
    result = {
        "thresholds": {s: float(v) for s, v in th.items()},  # unrounded (see qwen_prompt.py tune)
        "policy": {"precision_floor": floor, "chosen_by": "5-fold grouped cross-fitting, pooled macro F1"},
        "cv_by_floor": cv,
        "score_scale": score_scale(args.out) or "probability",
        "precision_rule_met": met,
        "false_alarm_rate_normal_val": round(fa, 4),
        "tuning_set": "trainval (scores_trainval.csv)", "tuning_labels": args.labels.as_posix(),
        "labeled_per_signal": {s: int(lab[s].notna().sum()) for s in trained},
        "excluded_fewshot_examples": excluded or None,
        "trainval_at_thresholds": metrics(sc, lab, pred, trained),
        "note": "trainval metrics use the scores the thresholds were set on (in-sample for the thresholds); "
                "cv_by_floor holds the held-out estimate",
    }
    (args.out / "thresholds.json").write_text(json.dumps(result, indent=2))
    print(f"{args.out}: floor {floor}; CV macro F1 by floor "
          + ", ".join(f"{k}: {v['macro_f1']}" for k, v in cv.items())
          + f"; normal_val flagged {fa:.3f}; thresholds " + ", ".join(f"{s[:5]} {v:.3f}" for s, v in th.items()))


# ---------------------------------------------------------------- LoRA epoch choice

def cmd_pick_epoch(args):
    lab = pd.read_csv(args.labels, dtype={"msg_id": str}).set_index("msg_id")
    folds = sorted(args.out.glob("fold*"))
    if not folds:
        sys.exit(f"no fold folders in {args.out}")
    epochs = sorted({int(p.stem.split("epoch")[1]) for f in folds for p in f.glob("heldout_epoch*.csv")})
    by_epoch = {}
    for e in epochs:
        parts = []
        for f in folds:
            p = f / f"heldout_epoch{e}.csv"
            if not p.exists():
                sys.exit(f"{p} missing: fold training not finished")
            parts.append(pd.read_csv(p, dtype={"msg_id": str}))
        oof = pd.concat(parts, ignore_index=True)
        if oof.msg_id.duplicated().any():
            sys.exit("a message is held out in two folds")
        by_epoch[e] = oof
    n = {len(v) for v in by_epoch.values()}
    expected = int(args.expect) if args.expect else None
    if len(n) != 1 or (expected and n != {expected}):
        sys.exit(f"held-out scores cover {n} messages per epoch, expected {expected or 'the same count'}")
    rows = {}
    for e, oof in by_epoch.items():
        lb = lab.loc[oof.msg_id].reset_index()
        aps = {}
        for s in TRAINED:
            m = lb[s].notna().values
            y = lb[s].values[m].astype(int)
            aps[s] = round(float(average_precision_score(y, oof[s].values[m])), 4) if y.any() else None
        rows[e] = {"macro_ap": round(float(np.mean([v for v in aps.values() if v is not None])), 4), "ap": aps}
    best = max(rows, key=lambda e: (rows[e]["macro_ap"], -e))  # ties: the earlier epoch
    by_epoch[best].to_csv(args.out / "scores_trainval.csv", index=False)
    logs = [json.loads((f / "train_log.json").read_text()) for f in folds if (f / "train_log.json").exists()]
    info = {"best_epoch": best, "by_epoch": rows, "folds": len(folds), "messages": n.pop(),
            "labels": args.labels.as_posix(),
            "fold_train_seconds": round(sum(lg.get("train_seconds_total", 0) for lg in logs), 1)}
    (args.out / "cv_epochs.json").write_text(json.dumps(info, indent=2))
    print(f"{args.out}: out-of-fold macro AP by epoch "
          + ", ".join(f"{e}: {r['macro_ap']}" for e, r in rows.items()) + f" -> epoch {best}")


# ---------------------------------------------------------------- LR + LoRA average

def cmd_average(args):
    tests = [s for s in args.sets if s in TEST_SETS]
    if tests and not (args.out / "thresholds.json").exists():
        sys.exit(f"tune {args.out} before averaging test sets {tests}")
    log_odds = [d.as_posix() for d in args.inputs if score_scale(d) == "log_odds"]
    if log_odds:
        sys.exit(f"{log_odds} hold log-odds scores; the average needs probabilities from every input")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        path = args.out / f"scores_{name}.csv"
        if path.exists() and not args.force:
            print(f"{path} exists, skipping")
            continue
        frames = [pd.read_csv(d / f"scores_{name}.csv", dtype={"msg_id": str}).set_index("msg_id")
                  for d in args.inputs]
        if any(set(f.index) != set(frames[0].index) for f in frames):
            sys.exit(f"{name}: the inputs score different messages")
        cols = [s for s in TRAINED if all(s in f for f in frames)]
        avg = sum(f.loc[frames[0].index, cols] for f in frames) / len(frames)
        avg.round(6).reset_index().to_csv(path, index=False)
        print(f"{name}: mean of {len(frames)} methods -> {path}")
    (args.out / "average_meta.json").write_text(json.dumps(
        {"inputs": [d.as_posix() for d in args.inputs], "how": "mean of the trained-signal scores"}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tune")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels", type=Path, default=LABELS)
    p.add_argument("--folds", type=Path, default=FOLDS)
    p.add_argument("--exclude-examples", type=Path, default=None,
                   help="few-shot: fewshot_examples.json; each example is left out for its own signal")
    p.set_defaults(fn=cmd_tune)
    p = sub.add_parser("pick-epoch")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels", type=Path, default=LABELS)
    p.add_argument("--expect", type=int, default=1799, help="messages expected out of fold (0: don't check)")
    p.set_defaults(fn=cmd_pick_epoch)
    p = sub.add_parser("average")
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_average)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
