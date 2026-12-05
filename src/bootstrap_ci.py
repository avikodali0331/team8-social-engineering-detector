"""
95% bootstrap intervals for the frozen test-set results (no tuning, no rescoring: it reads the saved
scores and thresholds and only resamples messages).

  test250: macro P / R / F1, per-signal F1, macro AP (score-based methods), for all five methods,
           plus paired differences between methods (same resamples for every method).
  probes:  F1 and AP per probe-only signal for zero-shot and few-shot.
  normal_test: share of messages flagged (false alarms).

Resampling unit: group_id (chunks of one email or messages of one dialogue are not independent), drawn with
replacement, B resamples, seed 8; percentile intervals. Point estimates are checked against the committed
eval files before anything is resampled.

Outputs (results/bootstrap/): ci_test250.csv, pairs_test250.csv, ci_probes.csv, ci_false_alarms.csv, meta.json

Usage (from the project folder, with PYTHONPATH=src):
    python src/bootstrap_ci.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from keyword_rules import SIGNALS, label_frame
from qwen_prompt import PROBE, load_set
from train_lr import scores as lr_score

SHORT = {"urgency": "URG", "fake_authority": "AUTH", "info_request": "INFO", "gift_offer": "GIFT",
         "too_good_to_be_true": "TGTBT", "age_probing": "AGE", "secrecy": "SEC", "platform_migration": "PLAT"}
QWEN = {"zero-shot": "results/zeroshot", "few-shot": "results/fewshot", "LoRA": "results/lora"}
PAIRS = [("logistic regression", "LoRA"), ("logistic regression", "keyword rules"), ("LoRA", "keyword rules"),
         ("LoRA", "few-shot"), ("few-shot", "zero-shot"), ("logistic regression", "few-shot")]


def group_weights(groups: np.ndarray, B: int, rng) -> np.ndarray:
    """B x n matrix: how often each message is drawn when groups are drawn with replacement."""
    codes, uniq = pd.factorize(groups)
    k = len(uniq)
    draws = rng.integers(0, k, size=(B, k))
    gcount = np.stack([np.bincount(d, minlength=k) for d in draws])  # B x k
    return gcount[:, codes].astype(float)  # B x n


def prf(y, p, W):
    """Weighted precision / recall / F1 for every resample (rows of W); 0 where undefined (zero_division=0)."""
    tp = W @ (y * p)
    fp = W @ ((1 - y) * p)
    fn = W @ (y * (1 - p))
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return prec, rec, f1


def avg_precision(y, s, W):
    """Weighted average precision for every resample; NaN where a resample has no positives."""
    out = np.full(len(W), np.nan)
    for b, w in enumerate(W):
        if (w * y).sum() > 0:
            out[b] = average_precision_score(y, s, sample_weight=w)
    return out


def ci(x):
    """95% percentile interval, ignoring NaN resamples."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def lr_model():
    """The frozen LR model (features, models, thresholds) saved by train_lr.py."""
    return joblib.load("results/lr_model.joblib")


def predictions(df, lr):
    """{method: (P DataFrame of 0/1, score DataFrame or None)} for the messages in df, frozen settings."""
    out = {"keyword rules": (label_frame(df[["text"]])[SIGNALS].reset_index(drop=True), None)}
    sc = lr_score(lr["models"], lr["features"].transform(df.text)).reset_index(drop=True)
    out["logistic regression"] = (pd.DataFrame({s: (sc[s] >= lr["thresholds"][s]).astype(int) for s in SIGNALS}), sc)
    return out


def qwen_predictions(set_name, msg_ids, methods=QWEN):
    out = {}
    for name, folder in methods.items():
        f = Path(folder) / f"scores_{set_name}.csv"
        if not f.exists():
            continue
        sc = pd.read_csv(f, dtype={"msg_id": str}).set_index("msg_id").loc[msg_ids].reset_index(drop=True)
        th = json.loads((Path(folder) / "thresholds.json").read_text())["thresholds"]
        cols = [s for s in th if s in sc]
        out[name] = (pd.DataFrame({s: (sc[s] >= th[s]).astype(int) for s in cols}), sc[cols])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--labels", type=Path, default=Path("data/labels/test250_final.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/bootstrap"))
    args = ap.parse_args()
    t0 = time.time()
    lr = lr_model()
    meta = {"B": args.B, "seed": args.seed, "unit": "group_id", "interval": "95% percentile"}

    # ---------------- test250
    df = load_set("test250", Path("data/splits"), Path("data/probes/probes.csv")).reset_index(drop=True)
    lab = pd.read_csv(args.labels, dtype={"msg_id": str}).set_index("msg_id").loc[df.msg_id].reset_index()
    Y = lab[SIGNALS].astype(int)
    preds = predictions(df, lr)
    preds.update(qwen_predictions("test250", df.msg_id))
    order = ["keyword rules", "logistic regression", "zero-shot", "few-shot", "LoRA"]

    # point estimates must equal the committed comparison table
    comp = pd.read_csv("results/comparison_test250.csv", index_col=0)
    ones = np.ones((1, len(df)))
    for m in order:
        P, _ = preds[m]
        f1s = [prf(Y[s].values, P[s].values, ones)[2][0] for s in SIGNALS]
        if abs(np.mean(f1s) - comp.loc[m, "macro_f1"]) > 0.0015:
            sys.exit(f"{m}: macro F1 {np.mean(f1s):.4f} != committed {comp.loc[m, 'macro_f1']} "
                     "(wrong model or scores?)")
    meta["test250"] = {"messages": len(df), "groups": int(df.group_id.nunique()),
                       "point_check": "matches comparison_test250.csv"}

    rng = np.random.default_rng(args.seed)
    W = group_weights(df.group_id.values, args.B, rng)
    boot, rows = {}, []
    for m in order:
        P, sc = preds[m]
        per = {s: prf(Y[s].values, P[s].values, W) for s in SIGNALS}
        pt = {s: prf(Y[s].values, P[s].values, ones) for s in SIGNALS}
        stats = {"macro_p": (np.mean([pt[s][0][0] for s in SIGNALS]), np.mean([per[s][0] for s in SIGNALS], axis=0)),
                 "macro_r": (np.mean([pt[s][1][0] for s in SIGNALS]), np.mean([per[s][1] for s in SIGNALS], axis=0)),
                 "macro_f1": (np.mean([pt[s][2][0] for s in SIGNALS]), np.mean([per[s][2] for s in SIGNALS], axis=0))}
        for s in SIGNALS:
            stats[f"f1_{SHORT[s]}"] = (pt[s][2][0], per[s][2])
        if sc is not None:
            aps = {s: avg_precision(Y[s].values, sc[s].values, W) for s in SIGNALS}
            stats["macro_ap"] = (np.mean([average_precision_score(Y[s], sc[s]) for s in SIGNALS]),
                                 np.mean([aps[s] for s in SIGNALS], axis=0))
        boot[m] = stats
        for k, (p, b) in stats.items():
            lo, hi = ci(b)
            rows.append({"method": m, "metric": k, "estimate": round(p, 3),
                         "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "ci_test250.csv", index=False)

    prow = []
    for a, b in PAIRS:
        for k in ["macro_f1", "macro_ap"]:
            if k not in boot[a] or k not in boot[b]:
                continue
            d = boot[a][k][1] - boot[b][k][1]
            lo, hi = ci(d)
            prow.append({"comparison": f"{a} - {b}", "metric": k, "difference": round(boot[a][k][0] - boot[b][k][0], 3),
                         "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                         "share_resamples_diff_le_0": round(float(np.mean(d <= 0)), 4)})
    pd.DataFrame(prow).to_csv(args.out / "pairs_test250.csv", index=False)

    # ---------------- probes (each probe is its own group)
    pr = pd.read_csv("data/probes/probes.csv", dtype={"msg_id": str})
    qp = qwen_predictions("probes", pr.msg_id, {k: v for k, v in QWEN.items() if k != "LoRA"})
    Wp = group_weights(pr.msg_id.values, args.B, np.random.default_rng(args.seed))
    onesp = np.ones((1, len(pr)))
    prow2 = []
    for m, (P, sc) in qp.items():
        for s in PROBE:
            y = pr[s].astype(int).values
            f1 = round(prf(y, P[s].values, onesp)[2][0], 3)
            f1_lo, f1_hi = np.round(ci(prf(y, P[s].values, Wp)[2]), 3)
            prow2.append({"method": m, "metric": f"f1_{SHORT[s]}", "estimate": f1, "ci_low": f1_lo, "ci_high": f1_hi})
            avgp = round(average_precision_score(y, sc[s]), 3)
            ap_lo, ap_hi = np.round(ci(avg_precision(y, sc[s].values, Wp)), 3)
            prow2.append({"method": m, "metric": f"ap_{SHORT[s]}", "estimate": avgp, "ci_low": ap_lo, "ci_high": ap_hi})
    pd.DataFrame(prow2).to_csv(args.out / "ci_probes.csv", index=False)
    meta["probes"] = {"messages": len(pr), "note": "synthetic, written by Claude; resampled per message"}

    # ---------------- normal_test false alarms
    nt = load_set("normal_test", Path("data/splits"), Path("data/probes/probes.csv")).reset_index(drop=True)
    npred = predictions(nt, lr)
    npred.update(qwen_predictions("normal_test", nt.msg_id))
    Wn = group_weights(nt.group_id.values, args.B, np.random.default_rng(args.seed))
    comp_pt = pd.read_csv("results/comparison_pool_test.csv", index_col=0)
    frow = []
    for m in order:
        flagged = npred[m][0].any(axis=1).astype(float).values
        rate = flagged.mean()
        if abs(rate - comp_pt.loc[m, "false_alarms_normal_test"]) > 0.0005:
            sys.exit(f"{m}: normal_test false alarms {rate:.4f} != committed "
                     f"{comp_pt.loc[m, 'false_alarms_normal_test']}")
        b = (Wn @ flagged) / Wn.sum(axis=1)
        lo, hi = ci(b)
        frow.append({"method": m, "flagged": int(flagged.sum()), "messages": len(nt), "rate": round(rate, 4),
                     "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                     "share_resamples_above_2pct": round(float(np.mean(b > 0.02)), 4)})
    pd.DataFrame(frow).to_csv(args.out / "ci_false_alarms.csv", index=False)
    meta["normal_test"] = {"messages": len(nt), "groups": int(nt.group_id.nunique()),
                           "point_check": "matches comparison_pool_test.csv"}

    meta["seconds"] = round(time.time() - t0, 1)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(pd.DataFrame(rows).pivot(index="method", columns="metric", values="estimate").loc[order].to_string())
    print(f"-> {args.out} ({meta['seconds']} s)")


if __name__ == "__main__":
    main()
