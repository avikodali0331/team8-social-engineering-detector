"""
Build the frozen few-shot example file used by qwen_prompt.py score --shots 8.

Trained signals (urgency, fake_authority, info_request, gift_offer, too_good_to_be_true):
  4 Yes + 4 No per signal, drawn from the pool's TRAIN split only, using keyword labels.
  At most one example per group. Up to 2 of the No examples come from phishing/spam.
  Messages of at most 40 words.

Probe-only signals (age_probing, secrecy, platform_migration):
  Read from data/fewshot/probe_examples.csv (signal, text, label), written and labeled by hand.
  Must contain 4 Yes + 4 No per signal; each signal's No examples are near misses for that signal.

Writes:
  data/fewshot/fewshot_examples.csv   -> signal, text, label, origin
  data/fewshot/fewshot_meta.json      -> seed, counts, sha256, overlap checks

Usage (from the project folder, with PYTHONPATH=src; refuses to overwrite the frozen file without --force):
    python src/build_fewshot.py
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from keyword_rules import SIGNALS as TRAINED
from qwen_prompt import PROBE

SEED = 8
N_PER_LABEL = 4
MAX_WORDS = 40
PHISH_SPAM = {"phishing", "spam"}

OUT = Path("data/fewshot/fewshot_examples.csv")
META = Path("data/fewshot/fewshot_meta.json")


def norm(s) -> str:
    return " ".join(str(s).lower().split())


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pick_trained(pool: pd.DataFrame) -> pd.DataFrame:
    train = pool[(pool.split == "train") & (pool.n_words <= MAX_WORDS)].copy()
    train["_norm"] = train.text.map(norm)
    used = set()
    rows = []

    for sig in TRAINED:
        avail = train[~train["_norm"].isin(used)]
        pos = avail[avail[sig] == 1]
        neg = avail[avail[sig] == 0]
        neg_ps = neg[neg.source_label.isin(PHISH_SPAM)]
        neg_other = neg[~neg.source_label.isin(PHISH_SPAM)]

        pos_sel = pos.sample(frac=1, random_state=SEED).groupby("group_id").head(1).head(N_PER_LABEL)
        n_neg_ps = N_PER_LABEL // 2
        neg_a = neg_ps.sample(frac=1, random_state=SEED).groupby("group_id").head(1).head(n_neg_ps)
        neg_b = neg_other.sample(frac=1, random_state=SEED).groupby("group_id").head(1).head(
            N_PER_LABEL - len(neg_a)
        )
        neg_sel = pd.concat([neg_a, neg_b])

        if len(pos_sel) < N_PER_LABEL or len(neg_sel) < N_PER_LABEL:
            raise SystemExit(f"{sig}: not enough unique train examples (pos={len(pos_sel)}, neg={len(neg_sel)}).")

        for _, r in pos_sel.iterrows():
            used.add(r["_norm"])
            rows.append({"signal": sig, "text": r.text, "label": 1, "origin": "pool_train_keyword"})
        for _, r in neg_sel.iterrows():
            used.add(r["_norm"])
            rows.append({"signal": sig, "text": r.text, "label": 0, "origin": "pool_train_keyword"})

    return pd.DataFrame(rows)


def load_probe(path: Path) -> pd.DataFrame:
    """Hand-written probe-only examples, one row per example: signal, text, label.
    Each signal has its own No examples (near misses written for that signal)."""
    raw = pd.read_csv(path)
    if not {"signal", "text", "label"} <= set(raw.columns):
        raise SystemExit(f"{path} needs columns signal, text, label; found {list(raw.columns)}")
    if raw.label.isna().any() or not raw.label.isin([0, 1]).all():
        raise SystemExit(f"{path}: label must be 0/1 in every row.")
    for sig in PROBE:
        for lbl in (1, 0):
            n = int(((raw.signal == sig) & (raw.label == lbl)).sum())
            if n != N_PER_LABEL:
                raise SystemExit(f"{sig}: need {N_PER_LABEL} rows with label {lbl}, found {n}.")
    out = raw[raw.signal.isin(PROBE)][["signal", "text", "label"]].copy()
    out["text"] = out.text.str.strip()
    out["origin"] = "probe_examples"
    return out.reset_index(drop=True)


def overlap_checks(out: pd.DataFrame, s: Path, pilot: Path, probes: Path) -> dict:
    """Exact-text overlaps (after lowercasing and whitespace) between the examples and every evaluation set."""
    ex_texts = set(out.text.map(norm))
    sources = {
        "test250": s / "test250.csv",
        "pool_val_test": s / "pool.csv",
        "normal_val": s / "normal_val.csv",
        "normal_test": s / "normal_test.csv",
        "pilot": pilot,
        "probes": probes,
    }
    result = {}
    for name, path in sources.items():
        if not path.exists():
            result[name] = "missing (skipped)"
            continue
        df = pd.read_csv(path)
        if name == "pool_val_test":
            df = df[df.split.isin(["val", "test"])]
        result[name] = int(df.text.map(norm).isin(ex_texts).sum())
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=Path("data/splits/pool.csv"))
    ap.add_argument("--probe-examples", type=Path, default=Path("data/fewshot/probe_examples.csv"))
    ap.add_argument("--splits", type=Path, default=Path("data/splits"))
    ap.add_argument("--pilot", type=Path, default=Path("annotation/pilot_sample_labeling.csv"))
    ap.add_argument("--probes", type=Path, default=Path("data/probes/probes.csv"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if OUT.exists() and not args.force:
        raise SystemExit(f"{OUT} exists. It is frozen; use --force only before any few-shot run.")

    pool = pd.read_csv(args.pool)
    trained = pick_trained(pool)
    probe = load_probe(args.probe_examples)
    out = pd.concat([trained, probe], ignore_index=True)

    if out.text.map(norm).duplicated().any():
        raise SystemExit("Duplicate texts in few-shot file. Fix the probe examples or rerun.")

    overlaps = overlap_checks(out, args.splits, args.pilot, args.probes)
    bad = {k: v for k, v in overlaps.items() if isinstance(v, int) and v > 0}
    if bad:
        raise SystemExit(f"Few-shot examples overlap evaluation data: {bad}. Remove or replace them.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    meta = {
        "seed": SEED,
        "max_words": MAX_WORDS,
        "per_signal_per_label": N_PER_LABEL,
        "rows": len(out),
        "counts": {f"{s}|{lab}": int(n) for (s, lab), n in out.groupby(["signal", "label"]).size().items()},
        "trained_source": "pool.csv split=train, keyword labels",
        "probe_source": args.probe_examples.as_posix(),
        "sha256": sha256(OUT),
        "probe_examples_sha256": sha256(args.probe_examples),
        "overlap_checks": overlaps,
    }
    META.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"\nWrote {OUT}. Commit it with the hash before any few-shot scoring.")


if __name__ == "__main__":
    main()
