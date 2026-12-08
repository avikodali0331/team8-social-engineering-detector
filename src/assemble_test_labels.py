"""
Final labels for the 250-message test set, from three sources (CLAUDE.md, labeling plan):
  check60    the 60 blind-check messages: Avi's and Vatsal's settled labels (annotation/check60_final.csv)
  consensus  messages where Claude and ChatGPT agreed on every signal (data/llm_labels/test250/consensus.csv)
  review     messages with at least one cell the apps didn't agree on; a person decided those cells
             (data/llm_labels/test250/review.csv), the agreed cells keep the consensus

Writes data/labels/test250_final.csv (msg_id, text, source_label, 8 signals, label_source) and
test250_final_summary.json. Checks that every cell is 0/1, that review.csv covers exactly the
open cells outside the check set and changes no agreed cell, and that each trained signal has at
least 25 positives (CLAUDE.md: otherwise top up with unused phishing before any method is scored).

--set test2 (round 2) builds data/labels/test2_final.csv the same way from data/llm_labels/test2: there is no
check set (consensus + review only), and the 25-positive rule is not applied (test2 measures urgency,
fake_authority and info_request only; CLAUDE.md, Splits).

Usage (from the project folder, with PYTHONPATH=src):
    python src/assemble_test_labels.py
    python src/assemble_test_labels.py --set test2
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from llm_label import SIGNALS, TRAINED

MIN_POSITIVES = 25


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["test250", "test2"], default="test250",
                    help="sets the defaults of the four paths below")
    ap.add_argument("--test", type=Path)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--check", type=Path, help="test250: annotation/check60_final.csv; test2: none")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.test = args.test or Path(f"data/splits/{args.set}.csv")
    args.run = args.run or Path(f"data/llm_labels/{args.set}")
    args.out = args.out or Path(f"data/labels/{args.set}_final.csv")
    if args.check is None and args.set == "test250":
        args.check = Path("annotation/check60_final.csv")

    test = pd.read_csv(args.test, dtype={"msg_id": str})
    cons = pd.read_csv(args.run / "consensus.csv", dtype={"msg_id": str}).set_index("msg_id")
    review = pd.read_csv(args.run / "review.csv", dtype={"msg_id": str}).set_index("msg_id")
    check = (pd.read_csv(args.check, dtype={"msg_id": str}).set_index("msg_id") if args.check
             else pd.DataFrame(columns=SIGNALS, index=pd.Index([], name="msg_id")))
    ids = test.msg_id

    problems = []
    if set(cons.index) != set(ids):
        problems.append(f"consensus.csv doesn't cover exactly the {len(ids)} test messages")
    if not set(check.index) <= set(ids):
        problems.append(f"{args.check} has messages outside the test set")
    if set(review.index) & set(check.index):
        problems.append("review.csv contains check-set messages")
    open_rows = cons.index[cons[SIGNALS].isna().any(axis=1) & ~cons.index.isin(check.index)]
    if set(review.index) != set(open_rows):
        problems.append(f"review.csv has {len(review)} rows; the open messages outside the check set are "
                        f"{len(open_rows)}: missing {sorted(set(open_rows) - set(review.index))[:3]}, "
                        f"extra {sorted(set(review.index) - set(open_rows))[:3]}")
    for frame, name in [(review, "review.csv"), (check, str(args.check))]:
        bad = ~frame[SIGNALS].isin([0, 1])
        if bad.values.any():
            problems.append(f"{name}: {int(bad.values.sum())} cells are not 0/1 (blank or other)")
    if not problems:
        agreed = cons.loc[review.index, SIGNALS].notna()
        changed = (review[SIGNALS] != cons.loc[review.index, SIGNALS]) & agreed
        if changed.values.any():
            problems.append(f"review.csv changes {int(changed.values.sum())} cells the apps agreed on")
    if problems:
        sys.exit("Not assembled:\n  " + "\n  ".join(problems))

    labels = cons.loc[ids, SIGNALS].copy()
    labels.loc[review.index, SIGNALS] = review[SIGNALS]
    if len(check):
        labels.loc[check.index, SIGNALS] = check[SIGNALS]
    labels = labels.astype(int)
    source = pd.Series("consensus", index=ids)
    source[review.index] = "review"
    source[check.index] = "check60"

    out = test[["msg_id", "text"] + (["source_label"] if "source_label" in test else [])].copy()
    for s in SIGNALS:
        out[s] = labels[s].values
    out["label_source"] = source.values
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    positives = {s: int(out[s].sum()) for s in SIGNALS}
    short = [s for s in TRAINED if positives[s] < MIN_POSITIVES] if args.set == "test250" else []
    n_cells_decided = int(cons.loc[review.index, SIGNALS].isna().values.sum())
    summary = {
        "messages": len(out),
        "by_label_source": out.label_source.value_counts().to_dict(),
        "cells_decided_in_review": n_cells_decided,
        # of the messages labeled by the apps (all but the check set), the share a person had to finish
        "share_adjudicated_outside_check_set": round((out.label_source == "review").sum()
                                                     / (out.label_source != "check60").sum(), 3),
        "share_human_labeled_check_set": round((out.label_source == "check60").mean(), 3),
        "positives": positives,
        "positives_by_source_label": out.groupby("source_label")[SIGNALS].sum().to_dict(orient="index")
        if "source_label" in out else None,
        "trained_signals_under_25": short,
    }
    args.out.with_name(args.out.stem + "_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["messages", "by_label_source", "cells_decided_in_review",
                                              "share_adjudicated_outside_check_set", "positives"]}, indent=2))
    print(f"-> {args.out}")
    if short:
        print(f"WARNING: under {MIN_POSITIVES} positives: {short}. Top up with unused phishing before scoring.")


if __name__ == "__main__":
    main()
