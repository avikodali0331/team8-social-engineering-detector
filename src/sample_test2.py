r"""
Sample a second, fresh test set for round 2 (decided Dec 8), plus a fresh set of normal messages.

Round 2 retrains on app labels and changes methods after the 250 test messages were scored, so
round-2 results on the 250 are "test set already seen". This set gives unseen numbers instead:

  * test2.csv: drawn the same way as test250.csv (sample_test250.py): only from groups used nowhere
    else (pool, both normal sets, the 250, the pilot), picked by source alone with no rule or model
    scores, at most 2 chunks per phishing email and 1 per other group, shuffled. Labeled by the apps
    like the 250, before any round-2 method is scored on it.
  * Mostly phishing: only a handful of unused spam is left (all of it is taken), so the set measures
    urgency, fake authority and information requests. Gift offers and too-good-to-be-true come
    almost only from SMS spam and stay measured on the 250.
  * normal_test2.csv: 500 SMS ham + 500 DailyDialog messages from groups unused anywhere (test2
    included), one per group, for the false-alarm rate. No labels needed.

Refuses to overwrite either file once it exists (--force).

Usage (from the project folder, with PYTHONPATH=src):
    python src/sample_test2.py --messages data/processed/messages.csv --splits data/splits \
        --pilot annotation/pilot_sample_labeling.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from build_splits import SEED, sample_by_source
from keyword_rules import SIGNALS, label_frame
from sample_test250 import COLUMNS, used_groups

TEST2_QUOTAS = {"phishing": 150, "legit_email": 30, "ham": 20, "chat": 20}  # + every unused spam message
NORMAL2_PER_SOURCE = 500  # ham and chat each


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True, help="folder with pool.csv, the normal sets and test250.csv")
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--force", action="store_true", help="overwrite existing test2.csv / normal_test2.csv")
    args = ap.parse_args()
    out_test, out_normal = args.splits / "test2.csv", args.splits / "normal_test2.csv"
    for f in (out_test, out_normal):
        if f.exists() and not args.force:
            raise SystemExit(f"{f} already exists. It may already be labeled or scored; use --force only if it isn't.")

    msgs = pd.read_csv(args.messages)
    used = used_groups(msgs, args.splits, args.pilot)
    used["test250"] = set(pd.read_csv(args.splits / "test250.csv")["group_id"])
    free = msgs[~msgs.group_id.isin(set().union(*used.values()))]

    quotas = dict(TEST2_QUOTAS, spam=int(free[free.source_label == "spam"].group_id.nunique()))
    test = sample_by_source(free, quotas).sample(frac=1, random_state=SEED)[COLUMNS]

    rest = free[~free.group_id.isin(set(test.group_id))]
    normal = sample_by_source(rest, {"ham": NORMAL2_PER_SOURCE, "chat": NORMAL2_PER_SOURCE})
    normal = normal.sample(frac=1, random_state=SEED)[COLUMNS]

    # disjointness checks (the rules in CLAUDE.md)
    overlap = {name: len(set(test.group_id) & groups) for name, groups in used.items()}
    overlap_normal = {name: len(set(normal.group_id) & groups) for name, groups in used.items()}
    assert not any(overlap.values()) and not any(overlap_normal.values()), (overlap, overlap_normal)
    assert not set(test.group_id) & set(normal.group_id)
    assert test.msg_id.is_unique and len(test) == sum(quotas.values())
    assert normal.msg_id.is_unique and len(normal) == 2 * NORMAL2_PER_SOURCE
    test.to_csv(out_test, index=False)
    normal.to_csv(out_normal, index=False)

    est = label_frame(test)[SIGNALS].sum().astype(int).to_dict()
    summary = {
        "test2": {"n": len(test), "by_source": test.source_label.value_counts().to_dict(),
                  "groups": int(test.group_id.nunique()), "groups_shared_with": overlap,
                  "keyword_rule_positives_estimate": est},
        "normal_test2": {"n": len(normal), "by_source": normal.source_label.value_counts().to_dict(),
                         "groups_shared_with": overlap_normal},
    }
    (args.splits / "test2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out_test} and {out_normal}. Next: llm_label.py batches for test2.")


if __name__ == "__main__":
    main()
