r"""
Sample the 2,000-message training pool, label it with the keyword rules,
and split it 80/10/10 into train / validation / test.

  * Source quotas weight the pool toward phishing and spam, so each signal
    has enough positives (a random sample would be ~84% DailyDialog chat).
  * At most 2 chunks per phishing email and 1 per other source group, for variety.
  * The 30 pilot messages (and the rest of their emails/dialogues) are excluded.
  * The split keeps every chunk of one email / dialogue in the same split
    (grouped by group_id) and balances signals across splits (stratified).
  * Two extra held-out sets of normal messages (SMS ham + DailyDialog), from
    groups not in the pool, measure false alarms: one for tuning the 2% cap,
    one for the final number.

Usage (from the project folder, with PYTHONPATH=src):
    python src/build_splits.py --messages data/processed/messages.csv \
        --pilot annotation/pilot_sample_labeling.csv --out data/splits
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from keyword_rules import SIGNALS, label_frame
from prepare_data import NEAR_DUP_THRESHOLD, dedup_key

SEED = 8
POOL_QUOTAS = {"phishing": 800, "spam": 450, "legit_email": 250, "ham": 250, "chat": 250}
MAX_PER_GROUP = {"phishing": 2}  # everything else: 1
NORMAL_HELDOUT = 1000            # per held-out normal set


def _shingles(text: str) -> set:
    words = re.sub(r"[^a-z0-9<> ]+", " ", str(text).lower()).split()
    return {" ".join(words[i:i + 3]) for i in range(len(words) - 2)}


def find_pilot_groups(msgs: pd.DataFrame, pilot_texts) -> set:
    """Groups holding a pilot message or a near-copy of one. Matching by exact text alone
    misses a pilot message when a rerun of the cleaning keeps a different copy of a
    duplicate (e.g. the same spam with different capitalization)."""
    pilot_keys = {dedup_key(t) for t in pilot_texts}
    pilot_sh = [s for s in (_shingles(t) for t in pilot_texts) if len(s) >= 6]
    groups = set(msgs.loc[msgs.text.isin(set(pilot_texts)) | msgs.text.map(dedup_key).isin(pilot_keys), "group_id"])
    for text, group in zip(msgs.text, msgs.group_id):
        sh = _shingles(text)
        if len(sh) >= 6 and any(len(sh & p) / len(sh | p) >= NEAR_DUP_THRESHOLD for p in pilot_sh):
            groups.add(group)
    return groups


def sample_by_source(msgs: pd.DataFrame, quotas: dict) -> pd.DataFrame:
    """Per source label: shuffle (seed 8), keep at most MAX_PER_GROUP chunks of each group, take the quota.
    Also used for the 250-message test set (sample_test250.py)."""
    parts = []
    for label, n in quotas.items():
        g = msgs[msgs.source_label == label]
        g = g.sample(frac=1, random_state=SEED).groupby("group_id").head(MAX_PER_GROUP.get(label, 1))
        if len(g) < n:
            raise SystemExit(f"Only {len(g)} available {label} messages, quota is {n}.")
        parts.append(g.head(n))
    return pd.concat(parts)


def stratify_key(row) -> str:
    # rarest positive signal first, so small signals spread evenly over splits
    for sig in ["too_good_to_be_true", "gift_offer", "info_request", "urgency", "fake_authority"]:
        if row[sig]:
            return sig
    return "none_" + row["source_label"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", type=Path, required=True)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    msgs = pd.read_csv(args.messages)
    pilot_groups = find_pilot_groups(msgs, pd.read_csv(args.pilot)["text"].tolist())
    available = msgs[~msgs.group_id.isin(pilot_groups)]

    pool = label_frame(sample_by_source(available, POOL_QUOTAS))
    pool["strat"] = pool.apply(stratify_key, axis=1)

    # 10 grouped, stratified folds: fold 0 = test, fold 1 = validation, rest = train
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    pool["split"] = "train"
    for fold, (_, idx) in enumerate(sgkf.split(pool, pool["strat"], pool["group_id"])):
        if fold == 0:
            pool.iloc[idx, pool.columns.get_loc("split")] = "test"
        elif fold == 1:
            pool.iloc[idx, pool.columns.get_loc("split")] = "val"
    pool = pool.drop(columns="strat")
    pool.to_csv(args.out / "pool.csv", index=False)

    # held-out normal messages for the false-alarm rate, from unused groups
    used = set(pool.group_id) | pilot_groups
    normal = msgs[msgs.source_label.isin(["ham", "chat"]) & ~msgs.group_id.isin(used)]
    normal = normal.sample(frac=1, random_state=SEED).groupby("group_id").head(1)
    normal = normal.groupby("source_label").head(NORMAL_HELDOUT)  # 1,000 ham + 1,000 chat
    normal = normal.sample(frac=1, random_state=SEED)
    half = len(normal) // 2
    normal.iloc[:half].to_csv(args.out / "normal_val.csv", index=False)
    normal.iloc[half:].to_csv(args.out / "normal_test.csv", index=False)

    summary = {
        "pool_by_source": pool.source_label.value_counts().to_dict(),
        "split_sizes": pool.split.value_counts().to_dict(),
        "positives_by_split": {s: pool[pool.split == s][SIGNALS].sum().astype(int).to_dict()
                               for s in ["train", "val", "test"]},
        "messages_with_no_signal_by_split": {s: int((pool[pool.split == s][SIGNALS].sum(axis=1) == 0).sum())
                                             for s in ["train", "val", "test"]},
        "groups_shared_across_splits": int(pool.groupby("group_id").split.nunique().gt(1).sum()),
        "normal_val": half, "normal_test": len(normal) - half,
        "pilot_groups_excluded": len(pilot_groups),
    }
    (args.out / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
