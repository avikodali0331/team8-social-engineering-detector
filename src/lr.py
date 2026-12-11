"""
TF-IDF + one-vs-rest logistic regression (baseline 2), for both rounds (Team 8).

Features: word 1-2 grams + character 3-5 grams (char_wb), min_df 2, sublinear tf, fitted on training text only.
One regression per trained signal, class_weight balanced; a blank training label leaves that message out for that
signal. C is chosen by the mean average precision of held-out scores against the app labels:
  round 1  train on pool train (keyword labels), held out = pool val; the final model is that model.
  round 2  5 grouped folds over pool train + val: each fold is scored by a model fitted on the other 4
           (out-of-fold scores); the final model is refit on all 1,799 messages with the chosen C.
Writes <folder>/scores_<val|trainval>.csv (held-out scores at the chosen C: the tuning scores),
scores_normal_val.csv, lr_log.json (C search, train vs held-out log loss, times) and lr_model.joblib (gitignored;
the fit is deterministic, so load_model refits it when it is missing).
"""
import platform

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from common import (POOL_APP, SEED, TRAINED, Timer, load_set, macro_ap, read_json, read_labels, record_timing,
                    write_json)

DIGITS = 6
MACHINE = f"{platform.processor() or platform.machine()} (CPU)"


class Features:
    """Word and character TF-IDF, fitted on training text only."""

    def __init__(self):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)

    def fit(self, texts):
        self.word.fit(texts)
        self.char.fit(texts)
        return self

    def transform(self, texts):
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()


def fit_all(X, Y: pd.DataFrame, rows, C) -> dict:
    """One regression per signal on `rows` (mask) where that signal has a label."""
    models = {}
    for s in TRAINED:
        m = rows & Y[s].notna().values
        models[s] = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED).fit(
            X[m], Y[s].values[m].astype(int))
    return models


def proba(models: dict, X) -> pd.DataFrame:
    return pd.DataFrame({s: m.predict_proba(X)[:, 1] for s, m in models.items()})


def write_scores(path, msg_ids, sc: pd.DataFrame):
    out = pd.DataFrame({"msg_id": list(msg_ids)})
    for s in sc:
        out[s] = np.round(sc[s].values, DIGITS)
    out.to_csv(path, index=False)


def held_out_splits(tv: pd.DataFrame, rnd: int):
    """[(train mask, held-out mask)] and the rows of the final model."""
    if rnd == 1:
        train = tv.split.values == "train"
        return [(train, ~train)], train
    fold = tv.fold.values
    return [(fold != k, fold == k) for k in sorted(set(fold))], np.ones(len(tv), bool)


def final_fit(texts, Y: pd.DataFrame, C):
    """The final model: features and one regression per signal on all of `texts`."""
    feats = Features().fit(texts)
    X = feats.transform(texts)
    return feats, fit_all(X, Y, np.ones(len(texts), bool), C), X


def load_model(folder, cfg: dict) -> dict:
    """The saved final model; lr_model.joblib is gitignored, so on a fresh clone it is refitted from the C in
    lr_log.json (deterministic: the same model). Writes nothing else."""
    path = folder / "lr_model.joblib"
    if not path.exists():
        C = read_json(folder / "lr_log.json")["C"]
        tv = load_set("trainval")
        _, final_rows = held_out_splits(tv, cfg["round"])
        Y = read_labels(cfg["train_labels"], tv.msg_id)
        feats, models, _ = final_fit(tv.text.values[final_rows], Y[final_rows].reset_index(drop=True), C)
        joblib.dump({"features": feats, "models": models, "C": C}, path)
        print(f"{folder}: refitted the final model (C {C}; lr_model.joblib is not kept in git)")
    return joblib.load(path)


def fit(folder, cfg: dict):
    folder.mkdir(parents=True, exist_ok=True)
    tv = load_set("trainval")
    texts = tv.text.values
    Y = read_labels(cfg["train_labels"], tv.msg_id)  # this method's training labels
    T = read_labels(POOL_APP, tv.msg_id)             # tuning labels: the apps' (both rounds, both arms)
    splits, final_rows = held_out_splits(tv, cfg["round"])

    with Timer() as t_cv:
        held = np.zeros(len(tv), bool)
        oof = {C: pd.DataFrame(np.nan, index=range(len(tv)), columns=TRAINED) for C in cfg["c_grid"]}
        for tr, te in splits:
            feats = Features().fit(texts[tr])
            X = feats.transform(texts)
            for C in cfg["c_grid"]:
                oof[C].loc[te, TRAINED] = proba(fit_all(X, Y, tr, C), X[te]).values
            held |= te
        oof = {C: v[held].round(DIGITS).reset_index(drop=True) for C, v in oof.items()}
        Th = T[held].reset_index(drop=True)
        c_search = {C: macro_ap(Th, oof[C]) for C in cfg["c_grid"]}
        C = max(c_search, key=c_search.get)
    write_scores(folder / f"scores_{cfg['tune_set']}.csv", tv.msg_id[held], oof[C])

    with Timer() as t_fit:
        feats, models, X = final_fit(texts[final_rows], Y[final_rows].reset_index(drop=True), C)
    joblib.dump({"features": feats, "models": models, "C": C}, folder / "lr_model.joblib")
    score(folder, ["normal_val"], models={"features": feats, "models": models})

    insample, Yf = proba(models, X), Y[final_rows].reset_index(drop=True)
    losses = {}
    for s in TRAINED:
        m, mt = Yf[s].notna().values, Th[s].notna().values
        losses[s] = {"train_log_loss": round(log_loss(Yf[s].values[m].astype(int), insample[s].values[m],
                                                      labels=[0, 1]), 4),
                     "heldout_log_loss": round(log_loss(Th[s].values[mt].astype(int),
                                                        oof[C][s].values[mt].clip(1e-7, 1 - 1e-7), labels=[0, 1]), 4)}
    write_json(folder / "lr_log.json", {
        "train_labels": str(cfg["train_labels"]), "round": cfg["round"], "n_train_final": int(final_rows.sum()),
        "n_heldout": int(held.sum()), "C": C,
        "c_search_heldout_mean_ap": {str(k): round(v, 4) for k, v in c_search.items()},
        "losses": losses, "loss_note": "train = final model on its own training labels; heldout = held-out scores "
                                       "at the chosen C against the app labels",
        "machine": MACHINE, "heldout_seconds": round(t_cv.seconds, 1), "train_seconds": round(t_fit.seconds, 2)})
    print(f"{folder}: C {C} (held-out mean AP " + ", ".join(f"{k}: {v:.4f}" for k, v in c_search.items()) + ")")


def score(folder, sets, cfg=None, models=None, limit=None):
    """Score sets with the final model (refitted if lr_model.joblib is missing: the fit is deterministic)."""
    if models is None:
        models = load_model(folder, cfg)
    for name in sets:
        df = load_set(name, limit)
        with Timer() as t:
            sc = proba(models["models"], models["features"].transform(df.text))
        write_scores(folder / f"scores_{name}.csv", df.msg_id, sc)
        record_timing(folder, name, len(df), t.seconds, MACHINE)
