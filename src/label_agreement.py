"""
Per-signal agreement (Cohen's kappa) for the test-set labels, in one table for the report.

Comparisons
  human_vs_human       Avi vs Vatsal, blind, on the 60 check messages
  claude_vs_chatgpt    the two labeling apps on all 250 test messages
  consensus_vs_humans  app consensus vs the settled human labels (check60_final) on the 60

n counts messages where both sides gave 1 or 0 for that signal (unsure / no consensus left out);
coverage = n / messages compared. kappa is blank when both sides are constant (no positives).

Usage (from the project folder, with PYTHONPATH=src):
    python src/label_agreement.py --out results/label_agreement.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from llm_label import agreement_table, load_label_file

RUN = Path("data/llm_labels/test250")
ANN = Path("annotation")
COMPARISONS = [
    ("human_vs_human", "check60", ANN / "check60_avi.csv", ANN / "check60_vatsal.csv"),
    ("claude_vs_chatgpt", "test250", RUN / "claude_labels.csv", RUN / "chatgpt_labels.csv"),
    ("consensus_vs_humans", "check60", ANN / "check60_final.csv", RUN / "consensus.csv"),
]


def build() -> pd.DataFrame:
    parts = []
    for name, subset, a_path, b_path in COMPARISONS:
        a, b = load_label_file(a_path), load_label_file(b_path)
        shared = len(set(a.msg_id) & set(b.msg_id))
        t = agreement_table(a, b)
        t.insert(0, "comparison", name)
        t.insert(1, "messages", shared)
        t.insert(2, "a", a_path.stem)
        t.insert(3, "b", b_path.stem)
        t["coverage"] = (t.n / shared).round(3)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/label_agreement.csv"))
    args = ap.parse_args()
    table = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.pivot(index="signal", columns="comparison", values="kappa")
          .reindex(table.signal.unique())[[c[0] for c in COMPARISONS]].to_string())
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
