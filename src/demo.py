"""
Demo for the code review (Team 8 · Avi Kodali and Vatsal Malkari): the trained detectors label a few messages, next
to the labels the messages really have, using the saved models and the frozen thresholds in results/.

  python src/demo.py                 13 test messages (phishing, spam, legit email, SMS ham, chat) + 3 probes;
                                     keyword rules and LR trained on app labels (CPU, a few seconds)
  python src/demo.py --lora          + LoRA Qwen2.5-1.5B trained on app labels (the committed adapter; downloads the
                                     base model, ~3 GB; a GPU takes seconds, a CPU about a second per message)
  python src/demo.py --probes 7b     + zero-shot Qwen2.5-7B for the three probe-only signals (GPU with 16 GB or more,
                                     e.g. a Colab L4); --probes 1.5b runs on a small GPU but is much weaker
  python src/demo.py --text "Your account will be locked in 24 hours, verify now" --text "see you at 6?"
                                     your own messages instead (no true labels to compare)
  python src/demo.py --seed 3        another draw of test messages;  --scores  also print every score

A signal is flagged when its score reaches the method's frozen threshold (results/<method>/thresholds_r2.json).
For test messages the demo also compares its live scores with the scores saved when the test set was scored, which
shows the saved models reproduce the reported results. Writes nothing except LR's gitignored model file, which
lr.load_model refits from lr_log.json the first time (deterministic, about a second).
"""
import argparse
import os
import sys
import textwrap
import time

import numpy as np
import pandas as pd

from common import LABELS, PROBE, PROBES, SHORT, SIGNALS, TRAINED
from experiment import METHODS, Q7, folder, thresholds
from keyword_rules import label_message

PER_SOURCE = {"phishing": 4, "spam": 3, "legit_email": 2, "ham": 2, "chat": 2}
PROBE_MODELS = {"7b": "zeroshot7", "1.5b": "zeroshot15"}


def test_messages(seed: int) -> pd.DataFrame:
    """A few messages of each source from Test 2 + Test 250 (final labels) and one probe per probe-only signal."""
    lab = pd.concat([pd.read_csv(LABELS / f"{s}_final.csv", dtype={"msg_id": str}).assign(set=s)
                     for s in ["test2", "test250"]], ignore_index=True)
    rows = [lab[lab.source_label == src].sample(n, random_state=seed) for src, n in PER_SOURCE.items()]
    probes = pd.read_csv(PROBES, dtype={"msg_id": str}).assign(set="probes")
    for i, s in enumerate(PROBE):
        rows.append(probes[probes[s] == 1].sample(1, random_state=seed + i))
    return pd.concat(rows, ignore_index=True)


def rules(texts) -> pd.DataFrame:
    return pd.DataFrame([label_message(t) for t in texts])[TRAINED].astype(float)


def lr_scores(texts) -> pd.DataFrame:
    import lr
    model = lr.load_model(folder("lr_app"), METHODS["lr_app"])
    return lr.proba(model["models"], model["features"].transform(list(texts)))


def lora_scores(texts) -> pd.DataFrame:
    import lora
    from peft import PeftModel
    cfg = METHODS["lora15_app"]
    torch, tok, model, device, amp, gpu = lora.setup(cfg["model"])
    if device == "cuda" and torch.cuda.get_device_properties(0).total_memory < 12e9:
        model = model.half()  # fp32 weights (as in the experiment) do not fit a small GPU; scores move slightly
        amp = torch.float16
    model = PeftModel.from_pretrained(model, folder("lora15_app") / "adapter").to(device)
    print(f"  LoRA 1.5B on {gpu}")
    sc = pd.DataFrame(lora.predict(torch, model, tok, list(texts), 8, device, amp), columns=TRAINED)
    del model
    lora.free_gpu()  # room for a second model on a small GPU
    return sc


def probe_scores(texts, key) -> pd.DataFrame:
    import prompting
    import torch
    cfg = METHODS[key]
    if cfg["model"] == Q7 and (not torch.cuda.is_available()
                               or torch.cuda.get_device_properties(0).total_memory < 15e9):
        sys.exit("--probes 7b needs a GPU with 16 GB or more (e.g. a Colab L4); try --probes 1.5b")
    rule, defs = prompting.load_definitions()
    scorer = prompting.YesNoScorer(cfg["model"], cfg.get("batch_size", 16))
    print(f"  {cfg['label']} on {scorer.device_name}")
    log_odds = bool(cfg.get("log_odds"))
    return pd.DataFrame({s: scorer.score([prompting.build_messages(t, s, rule, defs) for t in texts], log_odds)
                         for s in PROBE})


def saved_scores(key, msgs: pd.DataFrame, live: pd.DataFrame):
    """Largest |live - saved| score over the test messages that this method scored when its test sets were run."""
    diffs = []
    for name, part in msgs.groupby("set"):
        path = folder(key) / f"scores_{name}.csv"
        if not path.exists():
            continue
        saved = pd.read_csv(path, dtype={"msg_id": str}).set_index("msg_id").loc[part.msg_id, live.columns]
        diffs.append(np.abs(saved.values - live.loc[part.index].values).max())
    return max(diffs) if diffs else None


def flags(row, signals) -> str:
    return " ".join(SHORT[s] for s in signals if row[s] == 1) or "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", action="append", help="a message to label (repeat for several)")
    ap.add_argument("--lora", action="store_true", help="add LoRA 1.5B (app labels)")
    ap.add_argument("--probes", choices=list(PROBE_MODELS), help="add zero-shot prompting for the probe-only signals")
    ap.add_argument("--seed", type=int, default=8, help="which test messages to draw")
    ap.add_argument("--scores", action="store_true", help="print every score next to its threshold")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    if args.lora or args.probes:
        from transformers.utils import logging
        logging.set_verbosity_error()  # e.g. "score.weight MISSING": the head comes from the adapter
        logging.disable_progress_bar()

    if args.text:
        msgs = pd.DataFrame({"msg_id": [f"text{i + 1}" for i in range(len(args.text))], "text": args.text,
                             "source_label": "your text", "set": "text"})
    else:
        msgs = test_messages(args.seed)
    texts = msgs.text.tolist()

    methods = [("rules", "Keyword rules", TRAINED, rules), ("lr_app", "LR, app labels", TRAINED, lr_scores)]
    if args.lora:
        methods.append(("lora15_app", "LoRA 1.5B, app labels", TRAINED, lora_scores))
    if args.probes:
        key = PROBE_MODELS[args.probes]
        methods.append((key, METHODS[key]["label"], PROBE, lambda t, k=key: probe_scores(t, k)))

    print(f"Scoring {len(msgs)} messages:")
    results = {}
    for key, name, signals, fn in methods:
        t0 = time.perf_counter()
        sc = fn(texts)
        ms = 1000 * (time.perf_counter() - t0) / len(texts)  # model loading included
        if key == "rules":
            pred = sc
        else:
            th = thresholds(key)
            pred = pd.DataFrame({s: (sc[s] >= th[s]).astype(int) for s in signals})
        results[key] = (name, signals, sc, pred, ms)

    width = max(len(r[0]) for r in results.values()) + 2
    tally = {k: [0, 0] for k in results}  # messages fully right, messages compared
    for i, m in msgs.iterrows():
        print("\n" + textwrap.fill(f"{i + 1:>2}. [{m.source_label}] {m.text}", 110, subsequent_indent="    ",
                                   max_lines=4, placeholder=" ..."))
        known = [s for s in SIGNALS if s in m and pd.notna(m[s])]
        if known:
            note = "   (probes are labeled for AGE, SEC, PLAT only)" if m.set == "probes" else ""
            print(f"    {'true labels':<{width}}{flags(m, known):<30}{note}".rstrip())
        for key, (name, signals, sc, pred, _) in results.items():
            p = pred.loc[i]
            line = f"    {name:<{width}}{flags(p, signals)}"
            cover = [s for s in signals if s in known]
            if cover:
                missed = [SHORT[s] for s in cover if m[s] == 1 and p[s] == 0]
                extra = [SHORT[s] for s in cover if m[s] == 0 and p[s] == 1]
                verdict = "right" if not missed + extra else " ".join(
                    filter(None, [missed and "missed " + " ".join(missed), extra and "extra " + " ".join(extra)]))
                if not set(known) & set(TRAINED) <= set(signals):  # the probe-only prompt on a test message
                    verdict += f" (judged on {' '.join(SHORT[s] for s in signals)} only)"
                line = f"{line:<{width + 30}}" + verdict
                tally[key][0] += not (missed or extra)
                tally[key][1] += 1
            print(line)
            if args.scores and key != "rules":
                th = thresholds(key)
                print(" " * (4 + width) + "  ".join(f"{SHORT[s]} {sc.loc[i, s]:.3f}/{th[s]:.3f}" for s in signals))

    print("\nSummary")
    for key, (name, signals, sc, _, ms) in results.items():
        right, n = tally[key]
        scope = "" if set(TRAINED) <= set(signals) else f" on {', '.join(SHORT[s] for s in signals)}"
        parts = [f"{name:<{width}}", f"{right}/{n} messages fully right{scope}" if n else "no true labels",
                 f"{ms:.0f} ms per message incl. loading"]
        if key != "rules" and not args.text:
            d = saved_scores(key, msgs, sc)
            if d is not None:
                parts.append(f"max |live - saved test score| {d:.2g}")
        print("  " + " | ".join(parts))
    print("\nFlags at the frozen round-2 thresholds: " + ", ".join(f"{v} {k}" for k, v in SHORT.items()) + ".")


if __name__ == "__main__":
    main()
