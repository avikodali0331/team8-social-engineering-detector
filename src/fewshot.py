"""
Few-shot examples (Team 8): per signal 4 Yes + 4 No, shown to the prompted model before each question.

r1         data/fewshot/fewshot_examples.csv: trained signals from pool train by KEYWORD label (at most 40 words,
           one per group, 2 of the No from phishing/spam); probe-only signals from the hand-written
           data/fewshot/probe_examples.csv (Vatsal; each No a near miss for its signal).
r2-sheet   data/fewshot_r2/check_sheet.csv: ranked candidates from pool train by APP label. Trained signals:
           7 Yes (need 4), 4 scam near misses (other signal 1, need 2), 4 ordinary messages (need 2); probe-only
           signals: the 4 hand-written Yes, the 4 hand-written near misses (need 2) and 4 real-scam hard negatives
           (need 2). A person types ok = 1/0 in every row. If the sheet exists, the candidates are recomputed and
           must match it (its ok / note decisions are kept).
r2         data/fewshot_r2/fewshot_examples.csv: per slot the first `need` candidates (by rank) with ok = 1.
Every example is at most 40 words, one per group, no text twice, and none in an evaluation set (checked).
"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

from common import PROBE, PROBES, SEED, SPLITS, TRAINED, POOL_APP, write_json

MAX_WORDS = 40
PROBE_EXAMPLES = Path("data/fewshot/probe_examples.csv")
R1 = Path("data/fewshot/fewshot_examples.csv")
R2_DIR = Path("data/fewshot_r2")
SHEET, R2 = R2_DIR / "check_sheet.csv", R2_DIR / "fewshot_examples.csv"
SCAMS, ORDINARY = ["phishing", "spam"], ["legit_email", "ham", "chat"]
SLOTS_TRAINED = {"yes": (1, 4, 7), "near_miss": (0, 2, 4), "ordinary": (0, 2, 4)}  # label, needed, offered
SLOTS_PROBE = {"hand_yes": (1, 4, 4), "hand_near_miss": (0, 2, 4), "hard_negative": (0, 2, 4)}
SHEET_COLUMNS = ["signal", "slot", "need", "rank", "label", "ok", "note", "text", "source_label", "app_label",
                 "keyword_label", "msg_id", "origin"]


def norm(s) -> str:
    return " ".join(str(s).lower().split())


def sha256(path: Path) -> str:
    """Hash of the file with line endings normalized: a Windows (CRLF) and a Linux checkout give the same hash."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def eval_texts() -> dict:
    """Normalized texts of every evaluation set (examples must not appear in any of them)."""
    out = {n: set(pd.read_csv(SPLITS / f"{n}.csv").text.map(norm))
           for n in ["test250", "test2", "normal_val", "normal_test", "normal_test2"]}
    pool = pd.read_csv(SPLITS / "pool.csv")
    out["pool_val_test"] = set(pool[pool.split.isin(["val", "test"])].text.map(norm))
    out["pilot"] = set(pd.read_csv("annotation/pilot_sample_labeling.csv").text.map(norm))
    out["probes"] = set(pd.read_csv(PROBES).text.map(norm))
    return out


def check_and_write(out: pd.DataFrame, path: Path, meta: dict):
    for s in TRAINED + PROBE:
        n = out[out.signal == s].label.value_counts().to_dict()
        if n != {1: 4, 0: 4}:
            sys.exit(f"{s}: {n} (need 4 Yes + 4 No)")
    if out.text.map(norm).duplicated().any():
        sys.exit("a text is used twice")
    overlaps = {k: int(out.text.map(norm).isin(v).sum()) for k, v in eval_texts().items()}
    if any(overlaps.values()):
        sys.exit(f"examples overlap evaluation data: {overlaps}")
    out[["signal", "text", "label", "origin"]].to_csv(path, index=False)
    write_json(path.with_name("fewshot_meta.json"), {**meta, "rows": len(out), "seed": SEED, "max_words": MAX_WORDS,
                                                     "sha256": sha256(path), "overlap_checks": overlaps})
    print(f"{len(out)} examples -> {path}")


# ---------------------------------------------------------------- round 1

def build_r1():
    pool = pd.read_csv(SPLITS / "pool.csv")
    train = pool[(pool.split == "train") & (pool.n_words <= MAX_WORDS)].copy()
    train["_norm"] = train.text.map(norm)
    used, rows = set(), []

    def first_per_group(df, n):
        return df.sample(frac=1, random_state=SEED).groupby("group_id").head(1).head(n)

    for sig in TRAINED:
        avail = train[~train._norm.isin(used)]
        pos = first_per_group(avail[avail[sig] == 1], 4)
        neg = avail[avail[sig] == 0]
        neg_a = first_per_group(neg[neg.source_label.isin(SCAMS)], 2)
        neg_b = first_per_group(neg[~neg.source_label.isin(SCAMS)], 4 - len(neg_a))
        for frame, label in [(pos, 1), (pd.concat([neg_a, neg_b]), 0)]:
            if len(frame) < 4:
                sys.exit(f"{sig}: not enough unique training examples with label {label}")
            used |= set(frame._norm)
            rows += [{"signal": sig, "text": t, "label": label, "origin": "pool_train_keyword"} for t in frame.text]
    probe = pd.read_csv(PROBE_EXAMPLES)
    probe = probe[probe.signal.isin(PROBE)][["signal", "text", "label"]].assign(
        text=lambda d: d.text.str.strip(), origin="probe_examples")
    out = pd.concat([pd.DataFrame(rows), probe], ignore_index=True)
    check_and_write(out, R1, {"trained_source": "pool.csv split=train, keyword labels",
                              "probe_source": PROBE_EXAMPLES.as_posix(),
                              "probe_examples_sha256": sha256(PROBE_EXAMPLES)})


# ---------------------------------------------------------------- round 2

def candidate_sheet() -> pd.DataFrame:
    pool = pd.read_csv(SPLITS / "pool.csv", dtype={"msg_id": str})
    app = pd.read_csv(POOL_APP, dtype={"msg_id": str})
    app = app[app.split == "train"][["msg_id", "label_source"] + TRAINED + PROBE]
    raw = pd.read_csv(PROBE_EXAMPLES)
    rows = []
    for s in PROBE:  # the hand-written examples, pre-approved
        for slot, lab in [("hand_yes", 1), ("hand_near_miss", 0)]:
            sub = raw[(raw.signal == s) & (raw.label == lab)].sample(frac=1, random_state=SEED)
            rows += [{"signal": s, "slot": slot, "rank": k, "label": lab, "msg_id": "", "text": t.strip(),
                      "source_label": "hand_written", "app_label": "", "keyword_label": "",
                      "origin": "probe_examples", "ok": 1} for k, t in enumerate(sub.text, 1)]
    used = {norm(r["text"]) for r in rows}
    blocked = set().union(*eval_texts().values())
    tr = pool[(pool.split == "train") & ~pool.text.map(norm).isin(blocked) & (pool.n_words <= MAX_WORDS)]
    df = tr.merge(app, on="msg_id", suffixes=("_kw", "")).sample(frac=1, random_state=SEED)
    df["_norm"] = df.text.map(norm)

    def take(cands, signal, slot, label, offer, need):
        cands = cands[~cands._norm.isin(used)].groupby("group_id").head(1).head(offer)
        if len(cands) < need:
            sys.exit(f"{signal} {slot}: fewer than {need} candidates")
        for rank, (_, r) in enumerate(cands.iterrows(), 1):
            used.add(r._norm)
            rows.append({"signal": signal, "slot": slot, "rank": rank, "label": label, "msg_id": r.msg_id,
                         "text": r.text, "source_label": r.source_label,
                         "app_label": int(r[signal]) if pd.notna(r[signal]) else "",
                         "keyword_label": int(r[f"{signal}_kw"]) if f"{signal}_kw" in r else "",
                         "origin": ("pool_train_keyword" if r.label_source == "keyword" else "pool_train_app")
                         + ("_hard_negative" if slot == "hard_negative" else ""), "ok": ""})

    for s in TRAINED:
        others = [o for o in TRAINED if o != s]
        pools = {"yes": df[df[s] == 1],
                 "near_miss": df[(df[s] == 0) & df.source_label.isin(SCAMS) & (df[others] == 1).any(axis=1)],
                 "ordinary": df[(df[s] == 0) & df.source_label.isin(ORDINARY)]}
        for slot, (label, need, offer) in SLOTS_TRAINED.items():
            take(pools[slot], s, slot, label, offer, need)
    for s in PROBE:
        hard = df[(df[s] == 0) & df.source_label.isin(SCAMS) & (df[TRAINED] == 1).any(axis=1)
                  & (df.label_source != "keyword")]
        label, need, offer = SLOTS_PROBE["hard_negative"]
        take(hard, s, "hard_negative", label, offer, need)
    sheet = pd.DataFrame(rows)
    need = {k: v[1] for k, v in {**SLOTS_TRAINED, **SLOTS_PROBE}.items()}
    sheet["need"], sheet["note"] = sheet.slot.map(need), ""
    order, slots = {s: i for i, s in enumerate(TRAINED + PROBE)}, list(SLOTS_TRAINED) + list(SLOTS_PROBE)
    sheet = sheet.sort_values(["signal", "slot", "rank"], key=lambda c: c.map(order) if c.name == "signal"
                              else c.map(slots.index) if c.name == "slot" else c).reset_index(drop=True)
    return sheet[SHEET_COLUMNS]


def r2_sheet():
    new = candidate_sheet()
    if not SHEET.exists():
        R2_DIR.mkdir(parents=True, exist_ok=True)
        new.to_csv(SHEET, index=False)
        print(f"{len(new)} candidates -> {SHEET}: type ok = 1 where the label is right for the guide and the message "
              f"is a usable example, else 0; then run fewshot.py r2")
        return
    old = pd.read_csv(SHEET, dtype=str, keep_default_na=False)
    new = pd.read_csv(pd.io.common.StringIO(new.to_csv(index=False)), dtype=str, keep_default_na=False)
    cols = [c for c in SHEET_COLUMNS if c not in ("ok", "note")]
    if not old[cols].equals(new[cols]):
        sys.exit(f"{SHEET}: the recomputed candidates differ from the checked sheet (did the data or labels change?)")
    print(f"{SHEET}: candidates reproduce ({len(old)} rows; decisions kept)")


def build_r2(checked_by: str = "Claude Code (Claude Opus 5.5), Dec 8, at Avi's request"):
    sheet = pd.read_csv(SHEET, dtype={"msg_id": str}, keep_default_na=False)
    ok = pd.to_numeric(sheet.ok, errors="coerce")
    if not ok.isin([0, 1]).all():
        sys.exit(f"{SHEET}: {int((~ok.isin([0, 1])).sum())} rows without ok = 1/0")
    sheet["ok"] = ok.astype(int)
    rows = []
    for (s, slot), g in sheet.groupby(["signal", "slot"], sort=False):
        chosen = g[g.ok == 1].sort_values("rank").head(int(g.need.iloc[0]))
        if len(chosen) < int(g.need.iloc[0]):
            sys.exit(f"{s} {slot}: too few rows with ok = 1")
        rows.append(chosen)
    out = pd.concat(rows)
    out["label"] = out.label.astype(int)
    check_and_write(out, R2, {"checked_by": checked_by, "rejected_candidates": int((sheet.ok == 0).sum()),
                              "labels": POOL_APP.as_posix(), "check_sheet_sha256": sha256(SHEET),
                              "by_origin": out.origin.value_counts().to_dict()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["r1", "r2-sheet", "r2", "all"])
    args = ap.parse_args()
    if args.step in ("r1", "all"):
        build_r1()
    if args.step in ("r2-sheet", "all"):
        r2_sheet()
    if args.step in ("r2", "all"):
        build_r2()


if __name__ == "__main__":
    main()
