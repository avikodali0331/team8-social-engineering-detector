"""
The whole experiment, step by step (Team 8 · Avi Kodali and Vatsal Malkari). Every method of both rounds is one
entry of METHODS; each step skips work that is already saved, so a Colab session can resume.

  python src/experiment.py data               clean the raw corpora, draw the sets, build every label file and the
                                              few-shot example files (CPU; needs the raw data unzipped in data/raw)
  python src/experiment.py validate [M ...]   train / score the tuning set and normal_val / set the thresholds
  python src/experiment.py test [M ...]       score the test sets with the frozen thresholds (each test set once)
  python src/experiment.py report             tables with 95% bootstrap intervals + figures (evaluate.py, figures.py)
  python src/experiment.py list               the methods and what is done
Without method names, validate / test run every method (--cpu: only rules and LR, which need no GPU).

Round 1 (the primary results): methods trained on the keyword-rule labels of pool train; LR's C, LoRA's epoch and
  the thresholds chosen on the 200 pool val messages (app labels), precision floor 0.80. Test: test250, normal_test,
  probes; also test2 and normal_test2, to compare with round 2.
Round 2 (after round 1's test sets were scored): every choice by 5-fold cross-fitting over pool train + val; LR and
  LoRA trained on keyword labels or on app labels (the only difference between the two arms); a 7B arm (zero-shot,
  QLoRA); few-shot examples from app labels. Test: test2 + normal_test2 (unseen), test250 (seen), probes.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from common import POOL_APP, TRAINED, read_json

Q15, Q7 = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"
R1 = {"round": 1, "tune_set": "val"}
R2 = {"round": 2, "tune_set": "trainval"}
FEWSHOT_R1, FEWSHOT_R2 = "data/fewshot/fewshot_examples.csv", "data/fewshot_r2/fewshot_examples.csv"
C_R1 = [0.25, 1, 4, 16]
C_R2 = [0.0625, 0.25, 1, 4, 16, 64]  # round 1's grid plus one step at each end (round 2 picked both ends)

METHODS = {
    "rules": {"kind": "rules", "label": "Keyword rules"},
    # round 1
    "r1_lr": {**R1, "kind": "lr", "label": "LR, round 1", "train_labels": "keyword", "c_grid": C_R1},
    "r1_zeroshot": {**R1, "kind": "prompt", "label": "Zero-shot 1.5B, round 1", "model": Q15, "folder": "zeroshot15"},
    "r1_fewshot": {**R1, "kind": "prompt", "label": "Few-shot 1.5B, round 1", "model": Q15, "examples": FEWSHOT_R1},
    "r1_lora": {**R1, "kind": "lora", "label": "LoRA 1.5B, round 1", "model": Q15, "train_labels": "keyword",
                "epochs": 8},
    # round 2
    "lr_keyword": {**R2, "kind": "lr", "label": "LR, keyword labels", "train_labels": "keyword", "c_grid": C_R2},
    "lr_app": {**R2, "kind": "lr", "label": "LR, app labels", "train_labels": POOL_APP, "c_grid": C_R2},
    "zeroshot15": {**R2, "kind": "prompt", "label": "Zero-shot 1.5B, round 2", "model": Q15},
    "zeroshot7": {**R2, "kind": "prompt", "label": "Zero-shot 7B", "model": Q7, "log_odds": True, "batch_size": 8},
    "fewshot15": {**R2, "kind": "prompt", "label": "Few-shot 1.5B, round 2", "model": Q15, "examples": FEWSHOT_R2},
    "lora15_keyword": {**R2, "kind": "lora", "label": "LoRA 1.5B, keyword labels", "model": Q15,
                       "train_labels": "keyword", "epochs": 4},
    "lora15_app": {**R2, "kind": "lora", "label": "LoRA 1.5B, app labels", "model": Q15, "train_labels": POOL_APP,
                   "epochs": 4},
    "lora7_keyword": {**R2, "kind": "lora", "label": "QLoRA 7B, keyword labels", "model": Q7,
                      "train_labels": "keyword", "epochs": 3, "load_4bit": True},
    "lora7_app": {**R2, "kind": "lora", "label": "QLoRA 7B, app labels", "model": Q7, "train_labels": POOL_APP,
                  "epochs": 3, "load_4bit": True},
    "avg_lr_lora15_app": {**R2, "kind": "average", "label": "LR + LoRA 1.5B average, app labels",
                          "inputs": ["lr_app", "lora15_app"]},
}
TEST_SETS = {1: ["test250", "normal_test", "test2", "normal_test2", "probes"],
             2: ["test2", "normal_test2", "test250", "probes"]}
RESULTS = Path("results")


def folder(key: str) -> Path:
    return RESULTS / METHODS[key].get("folder", key)


def thresholds(key: str) -> dict:
    cfg = METHODS[key]
    return read_json(folder(key) / f"thresholds_r{cfg['round']}.json")["thresholds"]


def test_sets(key: str) -> list:
    cfg = METHODS[key]
    return [s for s in TEST_SETS[cfg["round"]] if s != "probes" or cfg["kind"] == "prompt"]  # only prompts score probes


def average(key: str, sets):
    """Mean of the input methods' trained-signal scores (probabilities), per set."""
    for name in sets:
        frames = [pd.read_csv(folder(k) / f"scores_{name}.csv", dtype={"msg_id": str}).set_index("msg_id")
                  for k in METHODS[key]["inputs"]]
        if any(set(f.index) != set(frames[0].index) for f in frames):
            sys.exit(f"{key} {name}: the inputs score different messages")
        folder(key).mkdir(parents=True, exist_ok=True)
        (sum(f.loc[frames[0].index, TRAINED] for f in frames) / len(frames)).round(6).reset_index().to_csv(
            folder(key) / f"scores_{name}.csv", index=False)


def score(key: str, sets, args):
    cfg, out = METHODS[key], folder(key)
    sets = [s for s in sets if not (out / f"scores_{s}.csv").exists()]
    if not sets:
        return
    if cfg["kind"] == "lr":
        import lr
        lr.score(out, sets, cfg, limit=args.limit)
    elif cfg["kind"] == "prompt":
        import prompting
        prompting.score(out, cfg, sets, args.limit, args.allow_other_gpu)
    elif cfg["kind"] == "lora":
        import lora
        lora.score(out, cfg, sets, args.limit, args.allow_other_gpu)
    elif cfg["kind"] == "average":
        average(key, sets)


def validate(key: str, args):
    cfg, out = METHODS[key], folder(key)
    if cfg["kind"] == "rules" or (out / f"thresholds_r{cfg['round']}.json").exists():
        return
    print(f"== validate {key}")
    if cfg["kind"] == "lr":
        import lr
        lr.fit(out, cfg)
    elif cfg["kind"] == "lora":
        import lora
        lora.fit(out, cfg, args.limit)
    else:  # prompt, average: score the tuning set and normal_val (LR / LoRA do it in fit)
        score(key, [cfg["tune_set"], "normal_val"], args)
    import tune
    tune.tune(out, cfg["round"], cfg["tune_set"], cfg.get("log_odds", False))


def test(key: str, args):
    cfg = METHODS[key]
    if cfg["kind"] == "rules":
        return
    if not (folder(key) / f"thresholds_r{cfg['round']}.json").exists():
        sys.exit(f"{key}: no thresholds yet; run validate first (test sets are scored only with frozen thresholds)")
    print(f"== test {key}")
    score(key, test_sets(key), args)


def data_step():
    import data
    import fewshot
    import labels
    if (data.RAW / "naz" / "Nazario_5.csv").exists():
        data.clean()
    else:
        print(f"raw data not unzipped in {data.RAW}: kept the committed {data.MESSAGES}")
    data.split()
    labels.build()
    fewshot.build_r1()
    fewshot.r2_sheet()
    fewshot.build_r2()


def list_methods():
    rows = []
    for key, cfg in METHODS.items():
        out = folder(key)
        rnd = cfg.get("round")
        rows.append({"method": key, "round": rnd, "kind": cfg["kind"], "folder": out.as_posix(),
                     "thresholds": "-" if cfg["kind"] == "rules" else (out / f"thresholds_r{rnd}.json").exists(),
                     "test sets scored": ", ".join(s for s in TEST_SETS.get(rnd, [])
                                                   if (out / f"scores_{s}.csv").exists())})
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    global RESULTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["data", "validate", "test", "report", "list"])
    ap.add_argument("methods", nargs="*", help="method keys (default: all)")
    ap.add_argument("--cpu", action="store_true", help="only the methods that need no GPU (rules, LR)")
    ap.add_argument("--results", type=Path, default=RESULTS, help="results folder (e.g. a scratch copy)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N messages of every set")
    ap.add_argument("--model", default=None, help="smoke test: use this model for every Qwen method")
    ap.add_argument("--allow-other-gpu", action="store_true", help="score on another GPU type than before")
    ap.add_argument("--bootstrap", type=int, default=5000, help="report: bootstrap resamples")
    args = ap.parse_args()
    RESULTS = args.results
    unknown = [m for m in args.methods if m not in METHODS]
    if unknown:
        sys.exit(f"unknown methods {unknown}; see: python src/experiment.py list")
    keys = args.methods or [k for k, c in METHODS.items() if not args.cpu or c["kind"] in ("rules", "lr")]
    if args.model:
        for c in METHODS.values():
            if "model" in c:
                c["model"] = args.model
    if args.step == "data":
        data_step()
    elif args.step == "list":
        list_methods()
    elif args.step == "report":
        import evaluate
        import figures
        evaluate.main(RESULTS, args.bootstrap)
        figures.main(RESULTS)
    else:
        for key in keys:
            (validate if args.step == "validate" else test)(key, args)


if __name__ == "__main__":
    import experiment  # one module object, so evaluate.py and figures.py see the same METHODS and RESULTS
    experiment.main()
