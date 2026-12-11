"""
Zero-shot and few-shot prompting of Qwen2.5-Instruct, one yes/no question per message and signal (Team 8).

The question is built from the frozen annotation guide (annotation/llm_guide.md): its core rule plus the signal's
definition, none of its examples. Score = P("Yes") / (P("Yes") + P("No")) on the first answer token. With
log_odds (the 7B model, which is so confident that rounded probabilities tie at 0 and 1) the score is
log P("Yes") - log P("No") instead, computed in fp32 from the Yes/No rows of the output layer: the same ranking.
Few-shot: the same question preceded by 8 earlier questions with their answers (4 Yes + 4 No per signal, from
the frozen example file, shuffled with seed 8). The examples used are saved to <folder>/fewshot_examples.json
and reused by every later run in that folder, so tuning and test sets see the same examples.
Writes <folder>/scores_<set>.csv (msg_id + 8 score columns), prompt_meta.json and timing.json.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import SEED, SIGNALS, Timer, check_device, load_set, read_json, record_timing, write_json

GUIDE = Path("annotation/llm_guide.md")
SYSTEM = ("You annotate short messages (SMS, email fragments, chat lines) for a research dataset on "
          "social-engineering signals. Answer each question with only Yes or No.")
QUESTION = """Rule: {rule}
In messages, <URL> stands for a link, <EMAIL> for an email address and <SECRET> for a hidden password.

Signal: {name}
Definition: {definition}

Message: \"\"\"{text}\"\"\"

Does this message show the signal "{name}"? Answer Yes or No."""


def load_definitions(guide_path: Path = GUIDE) -> tuple:
    """Core rule + {key: (name, definition)} parsed from the guide."""
    text = guide_path.read_text(encoding="utf-8")
    rule = re.search(r"^A signal counts only when.*$", text, re.M).group(0).strip()
    defs = {m.group(2): (m.group(1).strip(), m.group(3).strip())
            for m in re.finditer(r"^### (.+?) \(key: (\w+)\)\s*\nDefinition: (.+)$", text, re.M)}
    missing = [s for s in SIGNALS if s not in defs]
    if missing:
        raise SystemExit(f"No definition in {guide_path} for {missing}")
    return rule, defs


def build_messages(text: str, signal: str, rule: str, defs: dict, examples=()) -> list:
    """Chat for one (message, signal) question; few-shot examples come first as answered questions."""
    name, definition = defs[signal]
    chat = [{"role": "system", "content": SYSTEM}]
    for ex_text, ex_answer in examples:
        chat.append({"role": "user", "content": QUESTION.format(rule=rule, name=name, definition=definition,
                                                                text=ex_text)})
        chat.append({"role": "assistant", "content": "Yes" if ex_answer else "No"})
    chat.append({"role": "user", "content": QUESTION.format(rule=rule, name=name, definition=definition, text=text)})
    return chat


def load_examples(folder: Path, examples_path) -> dict:
    """{signal: [(text, 0/1), ...]}: reused from <folder>/fewshot_examples.json, else from the frozen file."""
    if not examples_path:
        return {s: [] for s in SIGNALS}
    saved = read_json(folder / "fewshot_examples.json")
    if saved:
        return {s: [tuple(e) for e in v] for s, v in saved["examples"].items()}
    ex = pd.read_csv(examples_path)
    out = {}
    for s in SIGNALS:
        rows = ex[ex.signal == s].sample(frac=1, random_state=SEED)
        out[s] = [(t, int(y)) for t, y in zip(rows.text, rows.label)]
    write_json(folder / "fewshot_examples.json", {"shots": len(out[SIGNALS[0]]), "seed": SEED, "examples": out,
                                                 "source": Path(examples_path).as_posix()})
    return out


class YesNoScorer:
    def __init__(self, model_name: str, batch_size: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.device_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=self.dtype).to(self.device).eval()
        self.batch_size = batch_size
        self.yes, self.no = self._ids(["Yes", "yes"]), self._ids(["No", "no"])

    def _ids(self, words):
        ids = [enc[0] for enc in (self.tok.encode(w, add_special_tokens=False) for w in words) if len(enc) == 1]
        if not ids:
            raise SystemExit(f"None of {words} is a single token for this tokenizer.")
        return ids

    def score(self, chats: list, log_odds: bool = False) -> np.ndarray:
        torch = self.torch
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
        order = np.argsort([len(p) for p in prompts])  # similar lengths together: less padding
        out = np.empty(len(prompts))
        for start in range(0, len(prompts), self.batch_size):
            idx = order[start:start + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(self.device)
            with torch.inference_mode():
                hidden = self.model.model(**enc).last_hidden_state[:, -1, :]  # last position only
                if log_odds:  # only the Yes/No rows of the output layer, in fp32 (fp16 logits step by ~0.02)
                    logits = hidden.float() @ self.model.lm_head.weight[self.yes + self.no].float().T
                    yes = torch.logsumexp(logits[:, :len(self.yes)], dim=-1)
                    no = torch.logsumexp(logits[:, len(self.yes):], dim=-1)
                else:
                    logits = self.model.lm_head(hidden).float()
                    yes = torch.logsumexp(logits[:, self.yes], dim=-1)
                    no = torch.logsumexp(logits[:, self.no], dim=-1)
            d = yes - no
            out[idx] = (d if log_odds else torch.sigmoid(d)).cpu().numpy()
        return out

    def close(self):
        del self.model
        self.torch.cuda.empty_cache()


def score(folder: Path, cfg: dict, sets, limit=None, allow_other_gpu=False):
    """Score sets that have no score file yet in <folder>."""
    sets = [s for s in sets if not (folder / f"scores_{s}.csv").exists()]
    if not sets:
        return
    folder.mkdir(parents=True, exist_ok=True)
    scale = "log_odds" if cfg.get("log_odds") else "probability"
    before = read_json(folder / "prompt_meta.json", {}).get("score_scale")
    if before and before != scale:
        raise SystemExit(f"{folder} holds {before} scores; one folder never mixes score scales")
    rule, defs = load_definitions()
    examples = load_examples(folder, cfg.get("examples"))
    scorer = YesNoScorer(cfg["model"], cfg.get("batch_size", 16))
    check_device(folder, scorer.device_name, allow_other_gpu)
    for name in sets:
        df = load_set(name, limit)
        res = df[["msg_id"]].copy()
        with Timer() as t:
            for sig in SIGNALS:
                res[sig] = scorer.score([build_messages(x, sig, rule, defs, examples[sig]) for x in df.text],
                                        scale == "log_odds").round(4 if scale == "log_odds" else 5)
        res.to_csv(folder / f"scores_{name}.csv", index=False)
        record_timing(folder, name, len(df), t.seconds, scorer.device_name)
        print(f"{folder.name} {name}: {len(df)} messages x {len(SIGNALS)} signals in {t.seconds:.0f}s")
    write_json(folder / "prompt_meta.json", {
        "model": cfg["model"], "examples": str(cfg.get("examples")), "device": scorer.device_name,
        "dtype": str(scorer.dtype), "batch_size": scorer.batch_size, "score_scale": scale,
        "system": SYSTEM, "question": QUESTION})
    if scorer.device == "cuda":
        scorer.close()

