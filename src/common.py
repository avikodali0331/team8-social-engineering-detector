"""Shared names, set loading and the metric helpers used by every stage (Team 8)."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from keyword_rules import SIGNALS as TRAINED

PROBE = ["age_probing", "secrecy", "platform_migration"]  # probe-only: no training labels
SIGNALS = TRAINED + PROBE
SHORT = {"urgency": "URG", "fake_authority": "AUTH", "info_request": "INFO", "gift_offer": "GIFT",
         "too_good_to_be_true": "TGTBT", "age_probing": "AGE", "secrecy": "SEC", "platform_migration": "PLAT"}
SEED = 8
SPLITS = Path("data/splits")
LABELS = Path("data/labels")
PROBES = Path("data/probes/probes.csv")
POOL_APP = LABELS / "pool_app.csv"  # app labels for pool train + val: round-2 training labels, tuning labels
MAX_FALSE_ALARM = 0.02


# ---------------------------------------------------------------- data

def load_set(name: str, limit: int = None) -> pd.DataFrame:
    """Messages of one set. train / val / test / trainval are rows of the pool."""
    if name in ("train", "val", "test", "trainval"):
        pool = pd.read_csv(SPLITS / "pool.csv", dtype={"msg_id": str})
        df = pool[pool.split.isin(["train", "val"] if name == "trainval" else [name])]
    elif name == "probes":
        df = pd.read_csv(PROBES, dtype={"msg_id": str})
    else:
        df = pd.read_csv(SPLITS / f"{name}.csv", dtype={"msg_id": str})
    df = df.reset_index(drop=True)
    return df.head(limit) if limit else df


def read_labels(source, msg_ids, signals=TRAINED) -> pd.DataFrame:
    """Labels for msg_ids, in that order; NaN = no label (the apps disagreed or were unsure).
    source: "keyword" (the rules-v2 labels in pool.csv) or a CSV with msg_id + signal columns."""
    path = SPLITS / "pool.csv" if source == "keyword" else Path(source)
    lab = pd.read_csv(path, dtype={"msg_id": str}).drop_duplicates("msg_id").set_index("msg_id")
    ids = [str(m) for m in msg_ids]
    missing = [m for m in ids if m not in lab.index]
    if missing:
        raise SystemExit(f"{path} has no row for {len(missing)} messages, e.g. {missing[:3]}")
    return lab.loc[ids, signals].apply(pd.to_numeric).reset_index(drop=True)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def record_timing(folder: Path, set_name: str, n_messages: int, seconds: float, device: str):
    """Adds one set's scoring time to <folder>/timing.json (model loading not included)."""
    t = read_json(folder / "timing.json", {})
    t[set_name] = {"messages": n_messages, "seconds": round(seconds, 2),
                   "ms_per_message": round(1000 * seconds / max(n_messages, 1), 3), "device": device}
    write_json(folder / "timing.json", t)


def check_device(folder: Path, device: str, allow: bool = False):
    """Thresholds can sit near 1, so every set of one method is scored on the same GPU type."""
    seen = {v.get("device") for v in read_json(folder / "timing.json", {}).values()} - {None}
    if seen and device not in seen and not allow:
        raise SystemExit(f"{folder} was scored on {sorted(seen)}, this machine has {device}. Use the same GPU type "
                         f"(Colab: Runtime > Change runtime type) or pass --allow-other-gpu and say so in the report.")


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0


# ---------------------------------------------------------------- thresholds

def best_threshold(y, p, floor):
    """Best F1 over thresholds t taken from the scores (flag p >= t) among those with precision >= floor; if none
    reaches the floor, best F1 overall. Ties go to the lowest threshold.
    Returns (threshold, floor met: True / False, or None when there is no floor)."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    u = np.unique(p)
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    tp = len(pos) - np.searchsorted(pos, u, side="left")
    fp = len(neg) - np.searchsorted(neg, u, side="left")
    fn = len(pos) - tp
    prec = tp / np.maximum(tp + fp, 1)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    if floor is None:
        return float(u[np.argmax(f1)]), None
    ok = prec >= floor
    if ok.any():
        return float(u[np.flatnonzero(ok)[np.argmax(f1[ok])]]), True
    return float(u[np.argmax(f1)]), False


def false_alarm_cap(thresholds: dict, normal: pd.DataFrame, signals) -> tuple:
    """Raise the threshold of the signal causing the most flags on normal messages until at most 2% of them
    trip any signal. Returns (thresholds, share flagged)."""
    th = dict(thresholds)
    while True:
        hits = pd.DataFrame({s: normal[s] >= th[s] for s in signals})
        rate = float(hits.any(axis=1).mean())
        if rate <= MAX_FALSE_ALARM:
            return th, rate
        worst = hits.sum().idxmax()
        above = np.sort(normal[worst][normal[worst] >= th[worst]].values)
        th[worst] = float(above[0]) + 1e-9  # just above the lowest flagged normal score


# ---------------------------------------------------------------- metrics (W: one row of weights per resample)

def prf(y, pred, W):
    """Precision, recall, F1 for every row of W (message weights); 0 where undefined. W = ones((1, n)) gives
    the plain estimate; rows of group-bootstrap counts give the resamples."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    tp, fp, fn = W @ (y * pred), W @ ((1 - y) * pred), W @ (y * (1 - pred))
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return prec, rec, f1


def average_precision(y, s, W):
    """Weighted average precision (as sklearn's) for every row of W; NaN where a resample has no positive."""
    order = np.argsort(-np.asarray(s, float), kind="mergesort")
    y, s, W = np.asarray(y, float)[order], np.asarray(s, float)[order], W[:, order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last position of each distinct score
    tp = np.cumsum(W * y, axis=1)[:, last]
    fp = np.cumsum(W * (1 - y), axis=1)[:, last]
    pos = tp[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = tp / pos
    out = (np.diff(np.c_[np.zeros(len(W)), rec], axis=1) * prec).sum(axis=1)
    out[pos[:, 0] == 0] = np.nan
    return out


def one(n):
    return np.ones((1, n))


def macro_ap(labels: pd.DataFrame, scores: pd.DataFrame, signals=TRAINED) -> float:
    """Mean average precision over signals, each on its labeled rows (blank cells left out)."""
    aps = []
    for s in signals:
        m = labels[s].notna().values
        y = labels[s].values[m].astype(int)
        if y.any():
            aps.append(average_precision_score(y, scores[s].values[m]))
    return float(np.mean(aps))


def group_weights(groups, B: int, seed: int = SEED) -> np.ndarray:
    """B x n: how often each message is drawn when its groups (group_id) are drawn with replacement."""
    codes, uniq = pd.factorize(np.asarray(groups))
    draws = np.random.default_rng(seed).integers(0, len(uniq), size=(B, len(uniq)))
    return np.stack([np.bincount(d, minlength=len(uniq)) for d in draws])[:, codes].astype(float)


def interval(x):
    """95% percentile interval, ignoring NaN resamples."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))
