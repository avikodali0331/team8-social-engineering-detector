"""
Round 2 few-shot examples, from app labels instead of keyword labels, checked by a person before use.
The round-1 file (data/fewshot/fewshot_examples.csv) stays frozen; this one goes to data/fewshot_r2/.

Per signal 8 examples (qwen_prompt.py score --shots 8 --examples data/fewshot_r2/fewshot_examples.csv):
  trained signals:   4 Yes   pool train messages with app label 1 (consensus of the two apps)
                     2 No    near misses: phishing/spam with app label 0 for this signal and 1 for another
                     2 No    ordinary messages: legit email (app label 0), ham or chat (keyword label 0)
  probe-only:        4 Yes   Vatsal's hand-written examples (data/fewshot/probe_examples.csv), as in round 1
                     2 No    2 of his 4 hand-written near misses for that signal
                     2 No    hard negatives: real phishing/spam with app label 0 for this signal and 1 for a
                             trained signal (round 1's probe-only signals fired on real scams)
All from pool train, at most 40 words, one message per group, no text used twice, none in an evaluation set.

  build   writes data/fewshot_r2/check_sheet.csv: ranked candidates per slot (more than needed), columns
          signal, slot, need, rank, label, ok, note, text, source_label, app_label, keyword_label, msg_id.
          A person reads each candidate against the guide and types ok = 1 (label right, usable example) or
          0; the hand-written probe rows come pre-filled with 1. Refuses to overwrite a sheet with decisions.
  freeze  takes per slot the first `need` candidates (by rank) with ok = 1 and writes
          data/fewshot_r2/fewshot_examples.csv (signal, text, label, origin) + fewshot_meta.json (sha256,
          counts, overlap checks, --checked-by). Refuses blank ok cells or too few ok rows.

Usage (from the project folder, with PYTHONPATH=src):
    python src/build_fewshot_r2.py build
    python src/build_fewshot_r2.py freeze --checked-by avi
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from build_fewshot import MAX_WORDS, norm
from build_splits import SEED
from keyword_rules import SIGNALS as TRAINED
from qwen_prompt import PROBE

OUT = Path("data/fewshot_r2")
SHEET = OUT / "check_sheet.csv"
EXAMPLES = OUT / "fewshot_examples.csv"
META = OUT / "fewshot_meta.json"
SCAMS = ["phishing", "spam"]
ORDINARY = ["legit_email", "ham", "chat"]
# slot: (label, number needed, number of candidates offered)
SLOTS_TRAINED = {"yes": (1, 4, 7), "near_miss": (0, 2, 4), "ordinary": (0, 2, 4)}
SLOTS_PROBE = {"hand_yes": (1, 4, 4), "hand_near_miss": (0, 2, 4), "hard_negative": (0, 2, 4)}
EVAL_SETS = ["test250", "test2", "normal_val", "normal_test", "normal_test2"]


def candidates(pool_tr: pd.DataFrame, app: pd.DataFrame, used: set) -> pd.DataFrame:
    """Ranked candidate rows for every slot; `used` (normalized texts) grows so no text repeats."""
    df = pool_tr[pool_tr.n_words <= MAX_WORDS].merge(app, on="msg_id", suffixes=("_kw", ""))
    df = df.sample(frac=1, random_state=SEED)
    df["_norm"] = df.text.map(norm)
    rows = []

    def take(pool, signal, slot, label, n_offer):
        pool = pool[~pool._norm.isin(used)].groupby("group_id").head(1).head(n_offer)
        for rank, (_, r) in enumerate(pool.iterrows(), 1):
            used.add(r._norm)
            rows.append({"signal": signal, "slot": slot, "rank": rank, "label": label, "msg_id": r.msg_id,
                         "text": r.text, "source_label": r.source_label,
                         "app_label": int(r[signal]) if pd.notna(r[signal]) else "",
                         "keyword_label": int(r[f"{signal}_kw"]) if f"{signal}_kw" in r else "",
                         "origin": ("pool_train_keyword" if r.label_source == "keyword" else "pool_train_app")
                         + ("_hard_negative" if slot == "hard_negative" else "")})
        return len(pool)

    for s in TRAINED:
        others = [o for o in TRAINED if o != s]
        lab = df[s]
        pools = {"yes": df[lab == 1],
                 "near_miss": df[(lab == 0) & df.source_label.isin(SCAMS) & (df[others] == 1).any(axis=1)],
                 "ordinary": df[(lab == 0) & df.source_label.isin(ORDINARY)]}
        for slot, (label, need, offer) in SLOTS_TRAINED.items():
            if take(pools[slot], s, slot, label, offer) < need:
                sys.exit(f"{s} {slot}: fewer than {need} candidates")
    for s in PROBE:
        hard = df[(df[s] == 0) & df.source_label.isin(SCAMS) & (df[TRAINED] == 1).any(axis=1)
                  & (df.label_source != "keyword")]
        label, need, offer = SLOTS_PROBE["hard_negative"]
        if take(hard, s, "hard_negative", label, offer) < need:
            sys.exit(f"{s} hard_negative: fewer than {need} candidates")
    return pd.DataFrame(rows)


def probe_rows(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    rows = []
    for s in PROBE:
        for slot, lab in [("hand_yes", 1), ("hand_near_miss", 0)]:
            sub = raw[(raw.signal == s) & (raw.label == lab)].sample(frac=1, random_state=SEED)
            for rank, (_, r) in enumerate(sub.iterrows(), 1):
                rows.append({"signal": s, "slot": slot, "rank": rank, "label": lab, "msg_id": "",
                             "text": r.text.strip(), "source_label": "hand_written", "app_label": "",
                             "keyword_label": "", "origin": "probe_examples", "ok": 1})
    return pd.DataFrame(rows)


def eval_texts(splits: Path, pilot: Path, probes: Path) -> dict:
    out = {n: set(pd.read_csv(splits / f"{n}.csv").text.map(norm)) for n in EVAL_SETS}
    pool = pd.read_csv(splits / "pool.csv")
    out["pool_val_test"] = set(pool[pool.split.isin(["val", "test"])].text.map(norm))
    out["pilot"] = set(pd.read_csv(pilot).text.map(norm))
    out["probes"] = set(pd.read_csv(probes).text.map(norm))
    return out


def cmd_build(args):
    if SHEET.exists() and not args.force:
        sheet = pd.read_csv(SHEET)
        if sheet.ok.notna().any() and (sheet.origin != "probe_examples").any():
            sys.exit(f"{SHEET} exists and may hold decisions; --force to rebuild")
    pool = pd.read_csv(args.pool, dtype={"msg_id": str})
    pool_tr = pool[pool.split == "train"]
    app = pd.read_csv(args.labels, dtype={"msg_id": str})
    app = app[app.split == "train"][["msg_id", "label_source"] + TRAINED + PROBE]
    probe = probe_rows(args.probe_examples)
    used = set(probe.text.map(norm))
    blocked = set().union(*eval_texts(args.splits, args.pilot, args.probes).values())
    cand = candidates(pool_tr[~pool_tr.text.map(norm).isin(blocked)], app, used)
    cand["ok"] = ""
    sheet = pd.concat([cand, probe], ignore_index=True)
    need = {**{k: v[1] for k, v in SLOTS_TRAINED.items()}, **{k: v[1] for k, v in SLOTS_PROBE.items()}}
    sheet["need"] = sheet.slot.map(need)
    sheet["note"] = ""
    order = {s: i for i, s in enumerate(TRAINED + PROBE)}
    slots = list(SLOTS_TRAINED) + list(SLOTS_PROBE)
    sheet = sheet.sort_values(["signal", "slot", "rank"], key=lambda c: c.map(order) if c.name == "signal"
                              else c.map(slots.index) if c.name == "slot" else c).reset_index(drop=True)
    cols = ["signal", "slot", "need", "rank", "label", "ok", "note", "text", "source_label", "app_label",
            "keyword_label", "msg_id", "origin"]
    OUT.mkdir(parents=True, exist_ok=True)
    sheet[cols].to_csv(SHEET, index=False)
    print(f"{len(sheet)} rows -> {SHEET}")
    print(sheet.groupby(["signal", "slot"], sort=False).size().to_string())
    print("Type ok = 1 where the label is right for the guide and the message is a usable example, else 0.")


def cmd_freeze(args):
    sheet = pd.read_csv(SHEET, dtype={"msg_id": str}, keep_default_na=False)
    ok = pd.to_numeric(sheet.ok, errors="coerce")
    if ok.isna().any() or not ok.isin([0, 1]).all():
        sys.exit(f"{SHEET}: {int((~ok.isin([0, 1])).sum())} rows without ok = 1/0")
    sheet["ok"] = ok.astype(int)
    rows = []
    for (s, slot), g in sheet.groupby(["signal", "slot"], sort=False):
        need = int(g.need.iloc[0])
        chosen = g[g.ok == 1].sort_values("rank").head(need)
        if len(chosen) < need:
            sys.exit(f"{s} {slot}: {len(chosen)} rows with ok = 1, need {need} (add candidates or relabel)")
        rows.append(chosen)
    out = pd.concat(rows)
    out["label"] = out.label.astype(int)
    for s in TRAINED + PROBE:
        n = out[out.signal == s].label.value_counts().to_dict()
        if n != {1: 4, 0: 4}:
            sys.exit(f"{s}: {n} (need 4 Yes + 4 No)")
    if out.text.map(norm).duplicated().any():
        sys.exit("a text is used twice")
    overlaps = {k: int(out.text.map(norm).isin(v).sum())
                for k, v in eval_texts(args.splits, args.pilot, args.probes).items()}
    if any(overlaps.values()):
        sys.exit(f"examples overlap evaluation data: {overlaps}")
    out[["signal", "text", "label", "origin"]].to_csv(EXAMPLES, index=False)
    meta = {"seed": SEED, "max_words": MAX_WORDS, "rows": len(out), "checked_by": args.checked_by,
            "rejected_candidates": int((sheet.ok == 0).sum()),
            "slots": {"trained": {k: v[1] for k, v in SLOTS_TRAINED.items()},
                      "probe_only": {k: v[1] for k, v in SLOTS_PROBE.items()}},
            "counts": {f"{s}|{lab}": int(n) for (s, lab), n in out.groupby(["signal", "label"]).size().items()},
            "by_origin": out.origin.value_counts().to_dict(),
            "labels": args.labels.as_posix(), "check_sheet_sha256": hashlib.sha256(SHEET.read_bytes()).hexdigest(),
            "sha256": hashlib.sha256(EXAMPLES.read_bytes()).hexdigest(), "overlap_checks": overlaps}
    META.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"-> {EXAMPLES}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--pool", type=Path, default=Path("data/splits/pool.csv"))
    common.add_argument("--labels", type=Path, default=Path("data/round2/train_labels_app.csv"))
    common.add_argument("--probe-examples", type=Path, default=Path("data/fewshot/probe_examples.csv"))
    common.add_argument("--splits", type=Path, default=Path("data/splits"))
    common.add_argument("--pilot", type=Path, default=Path("annotation/pilot_sample_labeling.csv"))
    common.add_argument("--probes", type=Path, default=Path("data/probes/probes.csv"))
    p = sub.add_parser("build", parents=[common])
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("freeze", parents=[common])
    p.add_argument("--checked-by", required=True, help="who checked the sheet, e.g. avi")
    p.set_defaults(fn=cmd_freeze)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
