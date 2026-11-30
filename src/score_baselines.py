r"""
Scores the two baselines (keyword rules, TF-IDF logistic regression) on any set with frozen settings:
the rules are frozen at v2, the LR model and its thresholds come from train_lr.py
(results/lr_model.joblib; tuned on pool val + normal_val only).

  labeled sets (test, test250, ...): precision / recall / F1 per trained signal against --labels
  normal sets (normal_val, normal_test): share of messages flagged (false alarms)

Each test set is scored once: the result file is not overwritten without --force.
--subset limits a labeled set to the messages in another file (e.g. the 60 check messages) and
--tag names that result, e.g. eval_test250_check60.json.

Usage (from the project folder, with PYTHONPATH=src):
    python src\score_baselines.py --set test250 --labels data\labels\test250_final.csv
    python src\score_baselines.py --set test250 --labels data\labels\test250_final.csv --subset annotation\check60_final.csv --tag check60
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from keyword_rules import SIGNALS, label_frame
from qwen_prompt import load_set
from train_lr import predict, report, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, help="test, test250, probes, normal_val, normal_test, ...")
    ap.add_argument("--labels", type=Path, help="labels CSV (msg_id + signal columns); default: the pool's "
                                                "keyword labels for val/test")
    ap.add_argument("--subset", type=Path, help="only the messages listed in this CSV (msg_id column)")
    ap.add_argument("--tag", default="", help="suffix for the result file name")
    ap.add_argument("--model", type=Path, default=Path("results/lr_model.joblib"))
    ap.add_argument("--splits", type=Path, default=Path("data/splits"))
    ap.add_argument("--probes", type=Path, default=Path("data/probes/probes.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/baselines"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    path = args.out / f"eval_{args.set}{'_' + args.tag if args.tag else ''}.json"
    if path.exists() and not args.force:
        sys.exit(f"{path} exists: this set was already scored (each test set is used once; --force to redo).")
    if not args.model.exists():
        sys.exit(f"{args.model} not found: run train_lr.py first (deterministic; it recreates the same model).")

    df = load_set(args.set, args.splits, args.probes)
    if args.subset:
        keep = set(pd.read_csv(args.subset, dtype={"msg_id": str}).msg_id)
        df = df[df.msg_id.isin(keep)].reset_index(drop=True)
    import __main__
    from train_lr import Features
    __main__.Features = Features  # model files saved by `python train_lr.py` before Nov 29 refer to __main__.Features
    lr = joblib.load(args.model)
    lr_scores = scores(lr["models"], lr["features"].transform(df.text))
    preds = {"keyword_rules": label_frame(df[["text"]])[SIGNALS].reset_index(drop=True),
             "logistic_regression": predict(lr_scores, lr["thresholds"])}

    result = {"set": args.set, "subset": str(args.subset) if args.subset else None, "messages": len(df),
              "lr_thresholds": {s: round(float(lr["thresholds"][s]), 4) for s in SIGNALS}}
    if args.set.startswith("normal"):
        for name, P in preds.items():
            result[name] = {"false_alarm_rate": round(float(P.any(axis=1).mean()), 4),
                            "flags_by_signal": P.sum().astype(int).to_dict()}
    else:
        if args.labels:
            lab = pd.read_csv(args.labels, dtype={"msg_id": str}).set_index("msg_id").loc[df.msg_id].reset_index()
        else:
            lab = df
        missing = [s for s in SIGNALS if s not in lab or lab[s].isna().any()]
        if missing:
            sys.exit(f"labels missing or blank for {missing}")
        for name, P in preds.items():
            sc = lr_scores if name == "logistic_regression" else None
            result[name] = report(lab[SIGNALS].astype(int), P, sc)

    args.out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    for name in preds:
        r = result[name]
        print(f"{name:20s}", r.get("macro", r.get("false_alarm_rate")))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
