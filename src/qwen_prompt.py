"""
Methods 3-4: Qwen2.5-1.5B-Instruct prompted per signal (zero-shot, and few-shot with --shots).

For every message and every one of the 8 signals, the model gets one yes/no question built
from the frozen annotation guide (annotation/llm_guide.md): the core rule plus that signal's
definition, and none of the guide's examples (examples are what few-shot adds).
Score = P("Yes") / (P("Yes") + P("No")) for the first answer token. With --log-odds (round 2, the 7B model) the score
is log P("Yes") - log P("No") instead: the same ranking, but a very confident model no longer ties at 0 and 1 once
scores are rounded. The scale is recorded in <out>/prompt_meta.json and later runs in that folder reuse it; probe-only
thresholds then start at 0 (= 0.5 as a probability).

Few-shot (--shots K, method 4): the same question, preceded by K earlier questions with their
answers. The examples come from one frozen file, data/fewshot/fewshot_examples.csv (signal, text,
label, origin; made by src/build_fewshot.py): per signal 4 Yes + 4 No. Trained signals: from the
pool's training split by keyword label (at most 40 words, 2 of the No examples from phishing/spam).
Probe-only signals: hand-written (data/fewshot/probe_examples.csv), each No a near miss for that
signal. The order within a signal is shuffled (seed 8). The examples used are saved to
<out>/fewshot_examples.json and reused by every later score run in that folder, so validation and test
see the same examples.

Subcommands
  score     write one score file per set: <out>/scores_<set>.csv (msg_id + 8 score columns).
            Sets: val, test (pool splits), normal_val, normal_test, test250, probes; round 2 adds trainval
            (pool train + val), test2 and normal_test2.
  tune      thresholds from validation only (pool val + normal_val), the same policy as the LR:
              trained signals: best F1 with precision >= 0.80 on pool val (keyword labels, or the
              app labels given with --val-labels; a blank cell leaves that message out for that signal);
              probe-only signals: no labeled validation data, so start at 0.5 (Yes more likely than No);
              then raise thresholds until <= 2% of normal_val messages trip any of the 8 signals.
            Writes <out>/thresholds.json. Prompts and thresholds are frozen after this.
            score also adds each set's run time to <out>/timing.json (model loading not included).
  evaluate  score one set against a labels file with the frozen thresholds. Each test set is
            used once (the 250 and the probes only after their labels are final).

Usage (from the project folder, with PYTHONPATH=src):
    python src/qwen_prompt.py score --sets val normal_val --out results/zeroshot
    python src/qwen_prompt.py tune --out results/zeroshot --val-labels data/llm_labels/poolval/consensus.csv
    python src/qwen_prompt.py score --sets test normal_test --out results/zeroshot
    python src/qwen_prompt.py evaluate --out results/zeroshot --set test
    python src/qwen_prompt.py score --sets val normal_val --shots 8 --out results/fewshot
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from keyword_rules import SIGNALS as TRAINED
from train_lr import apply_false_alarm_cap, best_threshold, labeled, load_val_labels, report

PROBE = ["age_probing", "secrecy", "platform_migration"]
ALL_SIGNALS = TRAINED + PROBE
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
GUIDE = Path("annotation/llm_guide.md")
FEWSHOT_EXAMPLES = Path("data/fewshot/fewshot_examples.csv")
SEED = 8

SYSTEM = ("You annotate short messages (SMS, email fragments, chat lines) for a research dataset on "
          "social-engineering signals. Answer each question with only Yes or No.")
QUESTION = """Rule: {rule}
In messages, <URL> stands for a link, <EMAIL> for an email address and <SECRET> for a hidden password.

Signal: {name}
Definition: {definition}

Message: \"\"\"{text}\"\"\"

Does this message show the signal "{name}"? Answer Yes or No."""


# ---------------------------------------------------------------- prompts

def load_definitions(guide_path: Path = GUIDE) -> tuple[str, dict]:
    """Core rule + {key: (name, definition)} parsed from the guide, so prompts follow the frozen guide."""
    text = guide_path.read_text(encoding="utf-8")
    rule = re.search(r"^A signal counts only when.*$", text, re.M).group(0).strip()
    defs = {}
    for m in re.finditer(r"^### (.+?) \(key: (\w+)\)\s*\nDefinition: (.+)$", text, re.M):
        defs[m.group(2)] = (m.group(1).strip(), m.group(3).strip())
    missing = [s for s in ALL_SIGNALS if s not in defs]
    if missing:
        raise SystemExit(f"No definition found in {guide_path} for: {missing}")
    return rule, defs


def build_messages(text: str, signal: str, rule: str, defs: dict, examples=None) -> list:
    """Chat messages for one (message, signal) question. `examples` (few-shot) are
    (text, yes/no) pairs shown first as earlier questions with their answers."""
    name, definition = defs[signal]
    chat = [{"role": "system", "content": SYSTEM}]
    for ex_text, ex_answer in (examples or []):
        chat.append({"role": "user", "content": QUESTION.format(rule=rule, name=name, definition=definition,
                                                                text=ex_text)})
        chat.append({"role": "assistant", "content": "Yes" if ex_answer else "No"})
    chat.append({"role": "user", "content": QUESTION.format(rule=rule, name=name, definition=definition, text=text)})
    return chat


def choose_examples(examples_path: Path, k: int) -> dict:
    """{signal: [(text, 0/1), ...]} from the frozen few-shot file; k examples per signal."""
    if not examples_path.exists():
        raise SystemExit(f"{examples_path} not found: run src/build_fewshot.py")
    ex = pd.read_csv(examples_path)
    out = {}
    for s in ALL_SIGNALS:
        rows = ex[ex.signal == s]
        if len(rows) != k:
            raise SystemExit(f"{examples_path}: {s} has {len(rows)} examples, --shots is {k}.")
        rows = rows.sample(frac=1, random_state=SEED)
        out[s] = [(t, int(y)) for t, y in zip(rows.text, rows.label)]
    return out


def load_or_choose_examples(out_dir: Path, k: int, examples_path: Path) -> dict:
    path = out_dir / "fewshot_examples.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["shots"] != k:
            raise SystemExit(f"{path} was made with --shots {saved['shots']}; use that or a new --out folder.")
        print(f"Reusing few-shot examples from {path}")
        return {s: [tuple(e) for e in v] for s, v in saved["examples"].items()}
    ex = choose_examples(examples_path, k)
    path.write_text(json.dumps({"shots": k, "seed": SEED, "examples": ex}, indent=2), encoding="utf-8")
    return ex


# ---------------------------------------------------------------- model

class YesNoScorer:
    def __init__(self, model_name: str, batch_size: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.dtype = dtype
        self.device_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.batch_size = batch_size
        self.yes = self._ids(["Yes", "yes"])
        self.no = self._ids(["No", "no"])

    def _ids(self, words):
        ids = []
        for w in words:
            enc = self.tok.encode(w, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
        if not ids:
            raise SystemExit(f"None of {words} is a single token for this tokenizer.")
        return ids

    def score(self, chats: list, log_odds: bool = False) -> np.ndarray:
        """P(Yes) / (P(Yes) + P(No)) for each chat, using only the first answer token (log_odds: the log of
        P(Yes) / P(No), which keeps confident answers apart)."""
        torch = self.torch
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
        order = np.argsort([len(p) for p in prompts])  # similar lengths together: less padding
        out = np.empty(len(prompts))
        for start in range(0, len(prompts), self.batch_size):
            idx = order[start:start + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(self.device)
            with torch.inference_mode():
                hidden = self.model.model(**enc).last_hidden_state[:, -1, :]  # last position only
                if log_odds:  # only the Yes/No rows of the output layer, in fp32: fp16 logits step by ~0.02
                    w = self.model.lm_head.weight[self.yes + self.no].float()
                    logits = hidden.float() @ w.T
                    yes = torch.logsumexp(logits[:, :len(self.yes)], dim=-1)
                    no = torch.logsumexp(logits[:, len(self.yes):], dim=-1)
                else:  # round 1 (probabilities): unchanged
                    logits = self.model.lm_head(hidden).float()
                    yes = torch.logsumexp(logits[:, self.yes], dim=-1)
                    no = torch.logsumexp(logits[:, self.no], dim=-1)
            d = yes - no
            out[idx] = (d if log_odds else torch.sigmoid(d)).cpu().numpy()
        return out


# ---------------------------------------------------------------- data

def load_set(name: str, splits: Path, probes: Path) -> pd.DataFrame:
    if name in ("train", "val", "test"):
        pool = pd.read_csv(splits / "pool.csv")
        return pool[pool.split == name].reset_index(drop=True)
    if name == "trainval":  # round 2: pool train + val, tuned by cross-fitting
        pool = pd.read_csv(splits / "pool.csv")
        return pool[pool.split.isin(["train", "val"])].reset_index(drop=True)
    if name == "probes":
        if not probes.exists():
            raise SystemExit(f"{probes} not found (the 50 probes).")
        return pd.read_csv(probes)
    path = splits / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"Unknown set {name}: {path} not found.")
    return pd.read_csv(path)


TEST_SETS = ("test", "normal_test", "test250", "probes", "test2", "normal_test2")


def current_device() -> str:
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def scored_test_sets(out: Path) -> list:
    """Test sets already scored in this results folder (after that, thresholds are frozen)."""
    return [s for s in TEST_SETS if (out / f"scores_{s}.csv").exists()]


def check_same_device(meta_path: Path, allow: bool):
    """Thresholds can sit near 1, so all of one method's sets must be scored on one GPU type."""
    if not meta_path.exists():
        return
    before = json.loads(meta_path.read_text()).get("device")
    now = current_device()
    if before and before != now and not allow:
        raise SystemExit(f"{meta_path.parent} was scored on {before}, this machine has {now}. Use the same GPU "
                         f"type for every set of a method (Colab: Runtime > Change runtime type), "
                         f"or pass --allow-other-gpu and say so in the report.")


def score_scale(out: Path):
    """"probability" or "log_odds" for the scores in this folder (None before the first score run)."""
    meta = out / "prompt_meta.json"
    if not meta.exists():
        return None
    return json.loads(meta.read_text()).get("score_scale", "probability")  # older runs: probabilities


def probe_start(out: Path) -> float:
    """Probe-only signals have no labeled validation data: start where Yes is as likely as No."""
    return 0.0 if score_scale(out) == "log_odds" else 0.5


def record_timing(out: Path, name: str, n_messages: int, n_prompts: int, seconds: float, device: str):
    """Adds one set's scoring time to <out>/timing.json (for comparing the methods' cost)."""
    path = out / "timing.json"
    t = json.loads(path.read_text()) if path.exists() else {}
    t[name] = {"messages": n_messages, "prompts": n_prompts, "seconds": round(seconds, 1),
               "ms_per_message": round(1000 * seconds / max(n_messages, 1), 1), "device": device}
    path.write_text(json.dumps(t, indent=2))


def cmd_score(args):
    rule, defs = load_definitions(args.guide)
    args.out.mkdir(parents=True, exist_ok=True)
    tests = [s for s in args.sets if s in TEST_SETS]
    if tests and not (args.out / "thresholds.json").exists():
        raise SystemExit(f"Run tune on validation before scoring test sets {tests}.")
    check_same_device(args.out / "prompt_meta.json", args.allow_other_gpu)
    before = score_scale(args.out)
    scale = "log_odds" if args.log_odds else (before or "probability")
    if before and before != scale and list(args.out.glob("scores_*.csv")):
        raise SystemExit(f"{args.out} holds {before} scores; --log-odds can't mix scales in one folder "
                         f"(use a new folder, or remove its scores and thresholds first).")
    log_odds = scale == "log_odds"
    examples = (load_or_choose_examples(args.out, args.shots, args.examples)
                if args.shots else {s: [] for s in ALL_SIGNALS})
    scorer = None
    for name in args.sets:
        path = args.out / f"scores_{name}.csv"
        if path.exists() and not args.force:
            print(f"{path} exists, skipping (--force to redo)")
            continue
        df = load_set(name, args.splits, args.probes)
        if args.limit:
            df = df.head(args.limit)
        scorer = scorer or YesNoScorer(args.model, args.batch_size)
        res = df[["msg_id"]].copy()
        t0 = time.time()
        for sig in args.signals:
            res[sig] = scorer.score([build_messages(t, sig, rule, defs, examples[sig])
                                     for t in df.text], log_odds).round(4 if log_odds else 5)
        res.to_csv(path, index=False)
        secs = time.time() - t0
        record_timing(args.out, name, len(df), len(df) * len(args.signals), secs, scorer.device_name)
        print(f"{name}: {len(df)} messages x {len(args.signals)} signals in {secs:.0f}s -> {path}")
    if scorer is None:
        return
    meta = {"model": args.model, "guide": args.guide.as_posix(), "shots": args.shots,
            "shots_by_signal": {s: len(examples[s]) for s in args.signals},
            "device": scorer.device_name, "dtype": str(scorer.dtype), "batch_size": args.batch_size,
            "score_scale": scale,
            "system": SYSTEM, "question": QUESTION}
    (args.out / "prompt_meta.json").write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------- thresholds and evaluation

def cmd_tune(args):
    done = scored_test_sets(args.out)
    if done and (args.out / "thresholds.json").exists():
        raise SystemExit(f"Thresholds in {args.out} are frozen: test sets {done} were already scored with them.")
    val = pd.read_csv(args.out / "scores_val.csv")
    nv = pd.read_csv(args.out / "scores_normal_val.csv")
    if args.val_labels:
        labels = load_val_labels(args.val_labels, val.msg_id)
    else:
        labels = load_set("val", args.splits, args.probes).set_index("msg_id").loc[val.msg_id].reset_index()
    signals = [s for s in ALL_SIGNALS if s in val.columns]
    th, met = {}, {}
    for s in signals:
        if s in TRAINED:
            m, y = labeled(labels[s])
            th[s], met[s] = best_threshold(y, val[s].values[m])
            th[s] = float(th[s])
        else:
            th[s], met[s] = probe_start(args.out), None  # no labeled validation data for probe-only signals
    th, fa = apply_false_alarm_cap(th, nv, signals)
    # not rounded: scores have 5 decimals and a capped threshold is a score + 1e-9, so rounding it to 5 decimals
    # would put it back on that score and flag the message again (above the 2% cap)
    out = {"thresholds": {s: float(v) for s, v in th.items()}, "precision_rule_met_on_val": met,
           "false_alarm_rate_normal_val": round(fa, 4),
           "val_labels": Path(args.val_labels).as_posix() if args.val_labels else "keyword",
           "val_labeled_per_signal": {s: int(labels[s].notna().sum()) for s in signals if s in TRAINED},
           "note": "trained signals: best F1 with precision >= 0.80 on pool val (val_labels); "
                   "probe-only: start at 0.5; then all raised until <= 2% of normal_val is flagged"}
    (args.out / "thresholds.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def probe_report(lab: pd.DataFrame, P: pd.DataFrame, sc: pd.DataFrame, signals: list) -> dict:
    """Precision / recall / F1 for signals scored one by one (probe-only signals)."""
    out = {}
    for s in signals:
        y = lab[s].astype(int)
        p, r, f, _ = precision_recall_fscore_support(y, P[s], average="binary", zero_division=0)
        out[s] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
                  "positives": int(y.sum()), "flagged": int(P[s].sum()),
                  "pr_auc": round(average_precision_score(y, sc[s]), 3) if y.any() else None}
    return out


def cmd_evaluate(args):
    path = args.out / f"eval_{args.set}{'_' + args.tag if args.tag else ''}.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} exists: this set was already evaluated (each test set is used once; --force).")
    th = json.loads((args.out / "thresholds.json").read_text())["thresholds"]
    sc = pd.read_csv(args.out / f"scores_{args.set}.csv", dtype={"msg_id": str})
    if args.subset:
        keep = set(pd.read_csv(args.subset, dtype={"msg_id": str}).msg_id)
        sc = sc[sc.msg_id.isin(keep)].reset_index(drop=True)
    result = {"set": args.set, "subset": args.subset.as_posix() if args.subset else None, "messages": len(sc),
              "thresholds": th}
    P = pd.DataFrame({s: (sc[s] >= th[s]).astype(int) for s in th})
    if args.set.startswith("normal"):
        result["false_alarm_rate"] = round(float(P.any(axis=1).mean()), 4)
        result["flags_by_signal"] = P.sum().astype(int).to_dict()
    else:
        lab = (pd.read_csv(args.labels, dtype={"msg_id": str}) if args.labels
               else load_set(args.set, args.splits, args.probes))
        lab = lab.set_index("msg_id").loc[sc.msg_id].reset_index()

        def has_labels(s):  # every message has a label for this signal, and the method scores it
            return s in lab.columns and s in th and lab[s].notna().all()

        if all(has_labels(s) for s in TRAINED):
            result["trained_signals"] = report(lab[TRAINED].astype(int), P[TRAINED], sc[TRAINED])
        probes = [s for s in PROBE if has_labels(s)]
        if probes:
            result["probe_signals"] = probe_report(lab, P, sc, probes)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True, help="results folder, e.g. results/zeroshot")
    common.add_argument("--splits", type=Path, default=Path("data/splits"))
    common.add_argument("--probes", type=Path, default=Path("data/probes/probes.csv"))

    p = sub.add_parser("score", parents=[common])
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--signals", nargs="+", default=ALL_SIGNALS)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--guide", type=Path, default=GUIDE)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--shots", type=int, default=0, help="few-shot examples per signal (method 4: 8)")
    p.add_argument("--examples", type=Path, default=FEWSHOT_EXAMPLES, help="frozen few-shot file (--shots)")
    p.add_argument("--allow-other-gpu", action="store_true", help="score on a different GPU type than before")
    p.add_argument("--limit", type=int, default=None, help="score only the first N messages (testing)")
    p.add_argument("--log-odds", action="store_true",
                   help="score = log P(Yes) - log P(No) (no ties for a confident model); kept for the folder")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("tune", parents=[common])
    p.add_argument("--val-labels", type=Path, default=None,
                   help="labels for pool val (msg_id + signals, blanks allowed), e.g. the app consensus; "
                        "default: the pool's keyword labels")
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("evaluate", parents=[common])
    p.add_argument("--set", required=True)
    p.add_argument("--labels", type=Path, default=None, help="labels CSV (msg_id + signal columns); "
                   "default: the pool's keyword labels for val/test")
    p.add_argument("--subset", type=Path, default=None, help="only the messages listed in this CSV, "
                   "e.g. annotation/check60_final.csv")
    p.add_argument("--tag", default="", help="suffix for the result file, e.g. check60")
    p.add_argument("--force", action="store_true", help="overwrite an existing eval file")
    p.set_defaults(fn=cmd_evaluate)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
