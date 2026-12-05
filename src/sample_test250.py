r"""
Sample the 250-message primary test set (labeled later by the Claude and ChatGPT apps,
with 60 of them blind-labeled by both of us).

  * Drawn only from groups (emails / SMS / dialogues) not used anywhere else: not in the
    pool, not in either held-out normal set, not in the pilot. Checked at the end.
  * Picked by source alone, at random within each source. No keyword-rule or model scores
    are used to choose messages, so the set doesn't lean toward what the rules already catch.
  * Source quotas aim at >= 25 positives per trained signal. All 105 unused spam messages
    are taken: spam is where gift offers and too-good-to-be-true offers are, and the pool
    used the rest. The keyword rules only estimate positives here (they miss many real
    signals); the real counts come from the app labels.
  * At most 2 chunks per phishing email and 1 per other group, as in the pool.
  * Rows are shuffled, so every batch of 25 mixes sources.

Usage (from the project folder, with PYTHONPATH=src):
    python src/sample_test250.py --messages data/processed/messages.csv --splits data/splits \
        --pilot annotation/pilot_sample_labeling.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from build_splits import SEED, find_pilot_groups, sample_by_source
from keyword_rules import SIGNALS, label_frame

TEST_QUOTAS = {"phishing": 100, "spam": 105, "legit_email": 15, "ham": 15, "chat": 15}
MIN_POSITIVES = 25
COLUMNS = ["msg_id", "text", "source", "source_label", "group_id", "n_words"]


def used_groups(msgs: pd.DataFrame, splits: Path, pilot: Path) -> dict:
    return {
        "pool": set(pd.read_csv(splits / "pool.csv")["group_id"]),
        "normal_val": set(pd.read_csv(splits / "normal_val.csv")["group_id"]),
        "normal_test": set(pd.read_csv(splits / "normal_test.csv")["group_id"]),
        "pilot": find_pilot_groups(msgs, pd.read_csv(pilot)["text"].tolist()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True, help="folder with pool.csv and the normal sets")
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing test250.csv")
    args = ap.parse_args()
    out = args.splits / "test250.csv"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists. It may already be labeled; use --force only if it isn't.")

    msgs = pd.read_csv(args.messages)
    used = used_groups(msgs, args.splits, args.pilot)
    all_used = set().union(*used.values())
    test = sample_by_source(msgs[~msgs.group_id.isin(all_used)], TEST_QUOTAS).sample(frac=1, random_state=SEED)[COLUMNS]

    # disjointness checks (the rules in CLAUDE.md)
    overlap = {name: len(set(test.group_id) & groups) for name, groups in used.items()}
    assert not any(overlap.values()), overlap
    assert test.msg_id.is_unique and len(test) == sum(TEST_QUOTAS.values())
    test.to_csv(out, index=False)

    rules = label_frame(test)[SIGNALS]
    est = rules.sum().astype(int).to_dict()
    summary = {
        "n": len(test),
        "by_source": test.source_label.value_counts().to_dict(),
        "groups": int(test.group_id.nunique()),
        "groups_shared_with": overlap,
        "keyword_rule_positives_estimate": est,
        "signals_below_target_by_rules": [s for s, n in est.items() if n < MIN_POSITIVES],
        "messages_with_no_rule_signal": int((rules.sum(axis=1) == 0).sum()),
    }
    (args.splits / "test250_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out}. Next: llm_label.py sheets (blind 60), then batches.")


if __name__ == "__main__":
    main()
