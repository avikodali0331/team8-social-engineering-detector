r"""
App labels for the pool's training split (round 2, decided Dec 8).

Round 1 trained LR and LoRA on keyword-rule labels, which miss about half the signals the guide counts.
Round 2 retrains on the apps' consensus for the phishing, spam and legit-email messages of pool train
(1,200; chat and ham keep their keyword labels, the rules rarely fire there and the guide rarely finds
a signal). To save hand work the apps get batches of 100 instead of 25.

Check that batches of 100 don't change the labels: the 25 pool-val messages of poolval batch_01, which
each app already labeled in a batch of 25, are shuffled in among the 1,200. `check` compares each app's
new labels on those 25 with its own earlier ones. They are dropped from the training labels.

  input  -> data/llm_labels/pooltrain/pool_train.csv (msg_id, text, source_label; 1,225 rows, shuffled
            seed 8) + check_msg_ids.json; then llm_label.py batches --size 100
  check  -> per app and signal, agreement of the new labels with the poolval run on the 25 (after
            llm_label.py parse + merge for the pooltrain run)

Usage (from the project folder, with PYTHONPATH=src):
    python src/pooltrain_labels.py input
    python src/llm_label.py batches --input data/llm_labels/pooltrain/pool_train.csv \
        --run data/llm_labels/pooltrain --size 100
    python src/pooltrain_labels.py check
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from build_splits import SEED
from llm_label import APPS, SIGNALS

RUN = Path("data/llm_labels/pooltrain")
POOLVAL = Path("data/llm_labels/poolval")
SOURCES = ["phishing", "spam", "legit_email"]
CHECK_BATCH = "batch_01"  # of the poolval run


def cmd_input(args):
    out = RUN / "pool_train.csv"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists (batches may be built from it); use --force to remake")
    pool = pd.read_csv("data/splits/pool.csv", dtype={"msg_id": str})
    train = pool[(pool.split == "train") & pool.source_label.isin(SOURCES)]
    check_ids = json.loads((POOLVAL / "run_meta.json").read_text(encoding="utf-8"))["batches"][CHECK_BATCH]
    check = pool[pool.msg_id.isin(check_ids)]
    assert len(check) == len(check_ids) and (check.split == "val").all()
    rows = pd.concat([train, check])[["msg_id", "text", "source_label"]].sample(frac=1, random_state=SEED)
    assert rows.msg_id.is_unique
    RUN.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out, index=False)
    (RUN / "check_msg_ids.json").write_text(json.dumps(
        {"from": f"{POOLVAL.as_posix()} {CHECK_BATCH}", "msg_ids": check_ids}, indent=2), encoding="utf-8")
    print(f"Wrote {out}: {len(train)} pool-train messages "
          f"({train.source_label.value_counts().to_dict()}) + {len(check)} pool-val check messages")


def cmd_check(args):
    ids = json.loads((RUN / "check_msg_ids.json").read_text(encoding="utf-8"))["msg_ids"]
    rows = []
    for app in APPS:
        new = pd.read_csv(RUN / f"{app}_labels.csv", dtype={"msg_id": str}).set_index("msg_id").loc[ids]
        old = pd.read_csv(POOLVAL / f"{app}_labels.csv", dtype={"msg_id": str}).set_index("msg_id").loc[ids]
        for s in SIGNALS:
            both = new[s].notna() & old[s].notna()  # blank = unsure
            rows.append({"app": app, "signal": s, "cells_both_decided": int(both.sum()),
                         "agree": int((new[s][both] == old[s][both]).sum()),
                         "unsure_old": int(old[s].isna().sum()), "unsure_new": int(new[s].isna().sum()),
                         "positives_old": int((old[s] == 1).sum()), "positives_new": int((new[s] == 1).sum())})
    table = pd.DataFrame(rows)
    table["agreement"] = (table.agree / table.cells_both_decided).round(3)
    table.to_csv(RUN / "batchsize_check.csv", index=False)
    print(table.to_string(index=False))
    print(f"\nWrote {RUN / 'batchsize_check.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("input", help="write pool_train.csv for llm_label.py batches")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_input)
    sub.add_parser("check", help="compare labels on the 25 check messages with the poolval run").set_defaults(
        func=cmd_check)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
