"""
Method 5: LoRA fine-tune of Qwen2.5-1.5B-Instruct with a classification head for the 5 trained signals.

Setup (from the project declaration): LoRA r=16, alpha=32 on the attention projections
(q, k, v, o); a new linear head on the last token's hidden state, one output per trained signal;
BCEWithLogitsLoss (multi-label). Trained on the pool's training split (keyword labels, 1,599
messages). The epoch kept is the one with the best macro average precision on pool val (keyword
labels, or the app labels given with --val-labels; blank cells are left out per signal), so
validation picks the epoch and (via qwen_prompt.py tune) the thresholds; the test sets are not used.
train starts by deleting this folder's old validation scores and thresholds (they belong to the old
adapter). Times: per epoch in train_log.json (train vs validation pass), scoring in timing.json.
Probe-only signals are not trained here (methods 3-4 only).

Precision: the base weights stay in fp32 and the forward pass runs under autocast (bf16 on GPUs
that support it, e.g. L4/A100; fp16 with loss scaling on a T4). Qwen in pure fp16 can overflow.
GPU training is seeded (8) but not bit-identical across runs or GPU types.

Subcommands
  train   fine-tune, keep the best epoch's adapter + head in <out>/adapter, log to <out>/train_log.json
  score   write <out>/scores_<set>.csv (msg_id + 5 scores) with the saved adapter; same set names
          as qwen_prompt.py (val, test, normal_val, normal_test, test250, probes)
Thresholds and evaluation reuse qwen_prompt.py:  tune --out <out>  /  evaluate --out <out> --set ...

Usage (from the project folder, with PYTHONPATH=src):
    python src/train_lora.py train --out results/lora --epochs 8 --val-labels data/llm_labels/poolval/consensus.csv
    python src/train_lora.py score --out results/lora --sets val normal_val
    python src/qwen_prompt.py tune --out results/lora --val-labels data/llm_labels/poolval/consensus.csv
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from keyword_rules import SIGNALS as TRAINED
from qwen_prompt import MODEL, TEST_SETS, check_same_device, load_set, record_timing, scored_test_sets
from train_lr import load_val_labels

SEED = 8
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def setup(model_name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(TRAINED), problem_type="multi_label_classification", dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    if device == "cuda":
        # bf16 only on Ampere or newer (L4, A100); Turing (T4, RTX 20xx) reports bf16 but emulates it slowly
        amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        gpu = torch.cuda.get_device_name(0)
    else:
        amp, gpu = None, "cpu"
    return torch, tok, model, device, amp, gpu


def batches(tok, texts, batch_size, max_len, device, order=None):
    order = np.arange(len(texts)) if order is None else order
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to(device)
        yield idx, enc


def predict(torch, model, tok, texts, batch_size, max_len, device, amp) -> np.ndarray:
    model.eval()
    out = np.empty((len(texts), len(TRAINED)))
    order = np.argsort([len(t) for t in texts])
    with torch.inference_mode():
        for idx, enc in batches(tok, texts, batch_size, max_len, device, order):
            with torch.autocast(device_type="cuda", dtype=amp, enabled=amp is not None):
                logits = model(**enc).logits
            out[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


def cmd_train(args):
    from peft import LoraConfig, TaskType, get_peft_model
    done = scored_test_sets(args.out)
    if done:
        raise SystemExit(f"{args.out} already has test scores {done}; retraining now would tune on test. "
                         f"Use a new --out folder only if the report says so.")
    for stale in ["scores_val.csv", "scores_normal_val.csv", "thresholds.json", "timing.json"]:
        if (args.out / stale).exists():
            (args.out / stale).unlink()
            print(f"removed {args.out / stale} (made with the previous adapter)")
    torch, tok, model, device, amp, gpu = setup(args.model)
    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
                     target_modules=TARGET_MODULES)  # SEQ_CLS also trains the new head ("score")
    model = get_peft_model(model, cfg).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"device {gpu}, autocast {amp}; trainable params {n_train:,} of {n_all:,}")

    train = load_set("train", args.splits, None)
    val = load_set("val", args.splits, None)
    if args.limit:
        train, val = train.head(args.limit), val.head(args.limit)
    yval = load_val_labels(args.val_labels, val.msg_id) if args.val_labels else val[TRAINED]
    mask = yval.notna().values  # cells with a label
    yv = yval.fillna(0).values
    Y = torch.tensor(train[TRAINED].values, dtype=torch.float32)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * math.ceil(len(train) / args.batch_size)
    warmup = max(1, int(0.06 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warmup, max(0.0, (steps - i) / max(1, steps - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    rng = np.random.RandomState(SEED)
    texts = train.text.tolist()

    args.out.mkdir(parents=True, exist_ok=True)
    log = {"model": args.model, "device": gpu, "autocast": str(amp), "seed": SEED, "r": args.r,
           "alpha": args.alpha, "dropout": args.dropout, "target_modules": TARGET_MODULES, "lr": args.lr,
           "batch_size": args.batch_size, "max_len": args.max_len, "epochs": args.epochs,
           "n_train": len(train), "n_val": len(val), "trainable_params": n_train,
           "val_labels": Path(args.val_labels).as_posix() if args.val_labels else "keyword",
           "val_labeled_per_signal": {s: int(mask[:, j].sum()) for j, s in enumerate(TRAINED)}, "history": []}
    best = -1.0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for idx, enc in batches(tok, texts, args.batch_size, args.max_len, device, rng.permutation(len(texts))):
            with torch.autocast(device_type="cuda", dtype=amp, enabled=amp is not None):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), Y[idx].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(idx)
            n += len(idx)
        train_secs = time.time() - t0
        pv = predict(torch, model, tok, val.text.tolist(), args.batch_size * 2, args.max_len, device, amp)
        cell_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.logit(torch.tensor(pv).clamp(1e-7, 1 - 1e-7)), torch.tensor(yv, dtype=torch.float64),
            reduction="none")
        val_loss = float(cell_loss[torch.tensor(mask)].mean())
        ap = {s: round(float(average_precision_score(yv[mask[:, j], j], pv[mask[:, j], j])), 4)
              if yv[mask[:, j], j].any() else None for j, s in enumerate(TRAINED)}
        macro = float(np.mean([v for v in ap.values() if v is not None]))
        row = {"epoch": epoch, "train_loss": round(total / n, 4), "val_loss": round(val_loss, 4),
               "val_macro_ap": round(macro, 4), "val_ap": ap, "train_seconds": round(train_secs, 1),
               "val_seconds": round(time.time() - t0 - train_secs, 1)}
        log["history"].append(row)
        print(json.dumps(row))
        if macro > best:
            best = macro
            log["best_epoch"] = epoch
            model.save_pretrained(args.out / "adapter")
        hist = log["history"]
        log["train_seconds_total"] = round(sum(h["train_seconds"] for h in hist), 1)
        log["train_seconds_to_best_epoch"] = round(sum(h["train_seconds"] for h in hist[:log["best_epoch"]]), 1)
        log["wall_seconds_total"] = round(time.time() - t_start, 1)
        (args.out / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"best epoch {log['best_epoch']} (val macro AP {best:.4f}); adapter in {args.out / 'adapter'}")


def cmd_score(args):
    from peft import PeftModel
    tests = [s for s in args.sets if s in TEST_SETS]
    if tests and not (args.out / "thresholds.json").exists():
        raise SystemExit(f"Run qwen_prompt.py tune --out {args.out} before scoring test sets {tests}.")
    check_same_device(args.out / "train_log.json", args.allow_other_gpu)
    torch, tok, model, device, amp, gpu = setup(args.model)
    model = PeftModel.from_pretrained(model, args.out / "adapter").to(device)
    for name in args.sets:
        path = args.out / f"scores_{name}.csv"
        if path.exists() and not args.force:
            print(f"{path} exists, skipping (--force to redo)")
            continue
        df = load_set(name, args.splits, args.probes)
        if args.limit:
            df = df.head(args.limit)
        t0 = time.time()
        sc = predict(torch, model, tok, df.text.tolist(), args.batch_size, args.max_len, device, amp)
        res = df[["msg_id"]].copy()
        for j, s in enumerate(TRAINED):
            res[s] = sc[:, j].round(5)
        res.to_csv(path, index=False)
        secs = time.time() - t0
        record_timing(args.out, name, len(df), len(df), secs, gpu)
        print(f"{name}: {len(df)} messages in {secs:.0f}s on {gpu} -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True, help="results folder, e.g. results/lora")
    common.add_argument("--splits", type=Path, default=Path("data/splits"))
    common.add_argument("--probes", type=Path, default=Path("data/probes/probes.csv"))
    common.add_argument("--model", default=MODEL)
    common.add_argument("--max-len", type=int, default=256)
    common.add_argument("--limit", type=int, default=None, help="first N messages only (testing)")

    p = sub.add_parser("train", parents=[common])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--val-labels", type=Path, default=None,
                   help="labels for pool val (msg_id + signals, blanks allowed) to pick the epoch; "
                        "default: the pool's keyword labels")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("score", parents=[common])
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-other-gpu", action="store_true", help="score on a different GPU type than training")
    p.set_defaults(fn=cmd_score)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
