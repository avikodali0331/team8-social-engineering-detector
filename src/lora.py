"""
LoRA fine-tuning of Qwen2.5-Instruct with a classification head for the 5 trained signals (Team 8).

LoRA r=16, alpha=32, dropout 0.05 on the attention projections (q, k, v, o); a new linear head on the last token
(Hugging Face SEQ_CLS), one output per trained signal; masked BCE-with-logits (a blank training label adds no loss;
without blanks this is BCEWithLogitsLoss); AdamW 2e-4, batch 8, at most 256 tokens, 6% warmup then linear decay;
seed 8 (GPU runs are not bit-identical). fp32 weights with autocast (bf16 on Ampere or newer, fp16 + loss scaling
on a T4). QLoRA (the 7B model): base weights in 4-bit NF4 with double quantization, the head kept in full precision.

The epoch is chosen by the macro average precision of held-out scores against the app labels (ties: the earlier):
  round 1  train on pool train (keyword labels), held out = pool val, 8 epochs; the adapter of the chosen epoch is
           kept (saved whenever held-out macro AP improves).
  round 2  5 grouped folds over pool train + val, every epoch scores its held-out fold (fold<k>/heldout_epoch<e>.csv);
           the out-of-fold scores pick the epoch; then a refit on all 1,799 messages with the same schedule stops
           after that epoch and is saved.
Writes <folder>/adapter/, fold<k>/train_log.json, epochs.json, scores_<val|trainval>.csv (held-out scores of the
chosen epoch: the tuning scores), scores_normal_val.csv; scores of other sets with score().
"""
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import (POOL_APP, SEED, TRAINED, Timer, check_device, load_set, macro_ap, read_labels, record_timing,
                    write_json)

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
R, ALPHA, DROPOUT, LR, BATCH, MAX_LEN = 16, 32, 0.05, 2e-4, 8, 256
DIGITS = 8


def setup(model_name: str, load_4bit: bool = False):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        # bf16 only on Ampere or newer (L4, A100); Turing (T4, RTX 20xx) emulates it slowly
        amp = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        device, gpu = "cuda", torch.cuda.get_device_name(0)
    else:
        amp, device, gpu = None, "cpu", "cpu"
    extra = {}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        extra = {"quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=amp,
            llm_int8_skip_modules=["score"]), "device_map": {"": 0}}  # the new head stays full precision
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(TRAINED), problem_type="multi_label_classification", dtype=torch.float32, **extra)
    model.config.pad_token_id = tok.pad_token_id
    return torch, tok, model, device, amp, gpu


def batches(tok, texts, batch_size, device, order):
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        yield idx, tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                       max_length=MAX_LEN).to(device)


def predict(torch, model, tok, texts, batch_size, device, amp) -> np.ndarray:
    model.eval()
    out = np.empty((len(texts), len(TRAINED)))
    with torch.inference_mode():
        for idx, enc in batches(tok, texts, batch_size, device, np.argsort([len(t) for t in texts])):
            with torch.autocast(device_type="cuda", dtype=amp, enabled=amp is not None):
                logits = model(**enc).logits
            out[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    return out.round(DIGITS)


def masked_bce(logits, y, m):
    """Mean BCE-with-logits over the labeled cells only (m = 1). A blank label (m = 0) adds no loss and no gradient;
    without blanks this equals torch's BCEWithLogitsLoss."""
    import torch
    cell = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
    return (cell * m).sum() / m.sum().clamp(min=1.0)


def free_gpu():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def train_run(cfg, out: Path, train: pd.DataFrame, Y: pd.DataFrame, held=None, T=None, stop_after=None,
              save_best=False, adapter: Path = None):
    """One training run. With held-out messages every epoch scores them (heldout_epoch<e>.csv) and logs loss and AP;
    save_best keeps the adapter of the best epoch. Without them (the refit) the adapter is saved after stop_after."""
    from peft import LoraConfig, TaskType, get_peft_model
    torch, tok, model, device, amp, gpu = setup(cfg["model"], cfg.get("load_4bit", False))
    if cfg.get("load_4bit"):
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=R, lora_alpha=ALPHA, lora_dropout=DROPOUT,
                                             target_modules=TARGET_MODULES))  # SEQ_CLS also trains the head
    if not cfg.get("load_4bit"):  # a 4-bit model is already on the GPU
        model = model.to(device)
    Yt = torch.tensor(Y.fillna(0).values, dtype=torch.float32)
    M = torch.tensor(Y.notna().values, dtype=torch.float32)  # 0 = blank cell, left out of the loss
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    epochs = cfg["epochs"]
    steps = epochs * math.ceil(len(train) / BATCH)
    warmup = max(1, int(0.06 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / warmup,
                                                                 max(0.0, (steps - i) / max(1, steps - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    rng = np.random.RandomState(SEED)
    texts = train.text.tolist()
    out.mkdir(parents=True, exist_ok=True)
    log = {"model": cfg["model"], "device": gpu, "autocast": str(amp), "load_4bit": bool(cfg.get("load_4bit")),
           "train_labels": str(cfg["train_labels"]), "n_train": len(train),
           "n_heldout": 0 if held is None else len(held),
           "epochs": epochs, "stop_after": stop_after, "trainable_params": sum(p.numel() for p in params),
           "history": []}
    best, t_start = -1.0, time.time()
    for epoch in range(1, (stop_after or epochs) + 1):
        model.train()
        t0, total = time.time(), 0.0
        for idx, enc in batches(tok, texts, BATCH, device, rng.permutation(len(texts))):
            with torch.autocast(device_type="cuda", dtype=amp, enabled=amp is not None):
                logits = model(**enc).logits
            loss = masked_bce(logits, Yt[idx].to(device), M[idx].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(idx)
        row = {"epoch": epoch, "train_loss": round(total / len(texts), 4), "train_seconds": round(time.time() - t0, 1)}
        if held is not None:
            pv = predict(torch, model, tok, held.text.tolist(), BATCH * 2, device, amp)
            pd.DataFrame(pv, columns=TRAINED).assign(msg_id=held.msg_id.values)[["msg_id"] + TRAINED].to_csv(
                out / f"heldout_epoch{epoch}.csv", index=False)
            mask, yv = T.notna().values, T.fillna(0).values
            cell = torch.nn.functional.binary_cross_entropy_with_logits(
                torch.logit(torch.tensor(pv).clamp(1e-7, 1 - 1e-7)), torch.tensor(yv), reduction="none")
            row["heldout_loss"] = round(float(cell[torch.tensor(mask)].mean()), 4)
            row["heldout_macro_ap"] = round(macro_ap(T, pd.DataFrame(pv, columns=TRAINED)), 4)
            if save_best and row["heldout_macro_ap"] > best:
                best = row["heldout_macro_ap"]
                model.save_pretrained(adapter)
        log["history"].append(row)
        log["train_seconds_total"] = round(sum(h["train_seconds"] for h in log["history"]), 1)
        log["wall_seconds_total"] = round(time.time() - t_start, 1)
        write_json(out / "train_log.json", log)
        print(f"{out}: {json.dumps(row)}")
    if held is None:
        model.save_pretrained(adapter)
    del model, opt
    free_gpu()


def fit(folder: Path, cfg: dict, limit=None):
    """Held-out runs (resumable: finished runs are skipped), the epoch choice, the refit (round 2), the tuning scores
    and normal_val scores."""
    tv = load_set("trainval")
    if limit:  # smoke tests: a few messages per split
        tv = tv.groupby("fold" if cfg["round"] == 2 else "split", group_keys=False).head(limit).reset_index(drop=True)
    Y, T = read_labels(cfg["train_labels"], tv.msg_id), read_labels(POOL_APP, tv.msg_id)
    if cfg["round"] == 1:
        splits = [(tv.split.values == "train", tv.split.values == "val")]
    else:
        splits = [(tv.fold.values != k, tv.fold.values == k) for k in sorted(set(tv.fold))]
    adapter = folder / "adapter"
    for k, (tr, te) in enumerate(splits):
        out = folder / f"fold{k}"
        if (out / f"heldout_epoch{cfg['epochs']}.csv").exists():
            continue
        train_run(cfg, out, tv[tr].reset_index(drop=True), Y[tr].reset_index(drop=True),
                  tv[te].reset_index(drop=True), T[te].reset_index(drop=True),
                  save_best=cfg["round"] == 1, adapter=adapter)

    by_epoch = {}
    for e in range(1, cfg["epochs"] + 1):
        oof = pd.concat([pd.read_csv(folder / f"fold{k}" / f"heldout_epoch{e}.csv", dtype={"msg_id": str})
                         for k in range(len(splits))], ignore_index=True)
        by_epoch[e] = (oof, macro_ap(T.set_index(tv.msg_id).loc[oof.msg_id].reset_index(drop=True), oof))
    best = max(by_epoch, key=lambda e: (round(by_epoch[e][1], 4), -e))  # ties (4 decimals): the earlier epoch
    by_epoch[best][0].to_csv(folder / f"scores_{cfg['tune_set']}.csv", index=False)
    logs = [json.loads((folder / f"fold{k}" / "train_log.json").read_text()) for k in range(len(splits))]
    write_json(folder / "epochs.json", {
        "best_epoch": best, "heldout_macro_ap": {e: round(v[1], 4) for e, v in by_epoch.items()},
        "heldout_messages": len(by_epoch[best][0]), "heldout_train_seconds": round(
            sum(lg["train_seconds_total"] for lg in logs), 1)})
    if cfg["round"] == 2 and not (adapter / "adapter_config.json").exists():
        train_run(cfg, folder / "refit", tv, Y, stop_after=best, adapter=adapter)
    score(folder, cfg, ["normal_val"], limit=limit)


def score(folder: Path, cfg: dict, sets, limit=None, allow_other_gpu=False):
    """Score sets that have no score file yet with the saved adapter."""
    sets = [s for s in sets if not (folder / f"scores_{s}.csv").exists()]
    if not sets:
        return
    from peft import PeftModel
    torch, tok, model, device, amp, gpu = setup(cfg["model"], cfg.get("load_4bit", False))
    check_device(folder, gpu, allow_other_gpu)
    model = PeftModel.from_pretrained(model, folder / "adapter")
    if not cfg.get("load_4bit"):
        model = model.to(device)
    for name in sets:
        df = load_set(name, limit)
        with Timer() as t:
            sc = predict(torch, model, tok, df.text.tolist(), 16, device, amp)
        pd.DataFrame(sc, columns=TRAINED).assign(msg_id=df.msg_id.values)[["msg_id"] + TRAINED].to_csv(
            folder / f"scores_{name}.csv", index=False)
        record_timing(folder, name, len(df), t.seconds, gpu)
        print(f"{folder.name} {name}: {len(df)} messages in {t.seconds:.0f}s on {gpu}")
    del model
    free_gpu()
