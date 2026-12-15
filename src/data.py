r"""
Stage 1, data (Team 8): clean the three source corpora into one table of short messages, then draw every set.

clean  -> data/processed/messages.csv (msg_id, text, source, source_label, group_id, n_words) + prepare_log.json
          source nazario | sms | dailydialog; source_label phishing | legit_email | spam | ham | chat;
          group_id = the email / dialogue / SMS a message came from (sets are always split by group).
          Each cleaning step removes a shortcut that would identify the source (each is explained where it happens).
split  -> data/splits/:
          pool.csv          2,000 keyword-labeled messages (source quotas), split 80/10/10 into train / val / test
                            by group, stratified by signal; `fold` (0-4) = round 2's cross-fitting folds over
                            train + val (grouped, stratified by source)
          normal_val.csv    1,000 SMS ham + chat from unused groups (the 2% false-alarm cap is set here)
          normal_test.csv   1,000 more (round 1's false-alarm rate)
          test250.csv       the primary test set: 250 messages from unused groups, picked by source only
          test2.csv         round 2's fresh test set (222 messages; mostly phishing: no unused spam is left)
          normal_test2.csv  1,000 unused normal messages (round 2's false-alarm rate)
          The 30 pilot messages and their groups (matched by text, dedup key or near-copy) are excluded from all.
          A split file that exists is never changed without --force (test sets are labeled by msg_id).

Raw data (unzip into data/raw/naz, data/raw/sms, data/raw/dd): Nazario_5.csv, SMSSpamCollection, DailyDialog csvs.
"""
import argparse
import ast
import hashlib
import html
import io
import json
import re
import tokenize
import unicodedata
from pathlib import Path

import pandas as pd
from datasketch import MinHash, MinHashLSH
from sklearn.model_selection import StratifiedGroupKFold

from common import SEED, SPLITS, TRAINED
from keyword_rules import label_frame

RAW = Path("data/raw")
MESSAGES = Path("data/processed/messages.csv")
PILOT = Path("annotation/pilot_sample_labeling.csv")
COLUMNS = ["msg_id", "text", "source", "source_label", "group_id", "n_words"]

CHUNK_MAX_WORDS = 60
FIRST_NAMES = ["Sam", "Maria", "David", "Priya", "James", "Chen", "Laura", "Omar", "Emily", "Daniel",
               "Sofia", "Michael", "Aisha", "Robert", "Grace", "Lucas", "Hannah", "Kevin", "Nina", "Paul"]
MIN_WORDS = 3
NEAR_DUP_THRESHOLD = 0.8  # Jaccard similarity on word 3-grams

# ---------------------------------------------------------------- normalization

ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u2028\u2029\u2060\ufeff]")  # zero-width chars, line separators, BOM
CURLY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
# bare domains like "monkey.org" or "paypal.com/login" (Nazario's inbox domain leaked through otherwise)
DOMAIN_RE = re.compile(r"\b[\w-]+(\.[\w-]+)*\.(com|org|net|edu|gov|io|info|biz|co\.uk|uk|us|ca|de|ru|br)\b(/\S*)?",
                       re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# Leftover HTML in emails. Only real tag names, so "<Forwarded from 88877>" in an SMS survives.
HTML_TAG_RE = re.compile(
    r"</?(a|b|i|u|p|br|hr|em|strong|font|div|span|center|table|tbody|thead|tr|td|th|ul|ol|li|img|"
    r"html|head|body|meta|title|style|script|link|h[1-6])\b[^<>]{0,300}>", re.I)
# The SMS corpus replaced numbers, times, links and emails with placeholders ("&lt;#&gt;" in 192
# ham messages and no other source). Put back ordinary values so they can't mark the source.
SMS_PLACEHOLDERS = [(re.compile(r"<#>"), "10"), (re.compile(r"<DECIMAL>"), "2.5"),
                    (re.compile(r"<TIME>"), "10:30"), (re.compile(r"<URL>"), "www.example.com"),
                    (re.compile(r"<EMAIL>"), "name@example.com")]
# Credentials typed out in emails ("PASSWORD: DAVISD84259"): keep the word, mask the value.
SECRET_RE = re.compile(r"\b(password|passwd|pwd|passcode|pin|user ?name|user ?id|login)(\s+is)?\s*[:=]\s*(?!<)[^\s<]+",
                       re.I)


def strip_markup(text: str) -> str:
    """Decode HTML entities, restore SMS placeholders, drop HTML tags."""
    for _ in range(3):  # &lt; &gt; &amp; &nbsp; &#8220; ..., some double-encoded (&amp;amp;)
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    for pat, value in SMS_PLACEHOLDERS:
        text = pat.sub(value, text)
    return HTML_TAG_RE.sub(" ", text)


def mask_secrets(text: str) -> str:
    """Run after URL/email masking, so "Login: <URL>" keeps its link placeholder."""
    return SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2) or ''}: <SECRET>", text)


def normalize(text: str) -> str:
    """Same cleaning for every source, so formatting can't reveal the source."""
    text = strip_markup(str(text))
    text = unicodedata.normalize("NFKC", text)  # nbsp -> space, fancy forms -> plain
    text = ZERO_WIDTH.sub("", text)
    text = text.translate(CURLY)  # one apostrophe/quote style for every source
    # Mask emails and URLs. Nazario phishing mentions the collector's own inbox
    # (monkey.org) in ~38% of emails; leaving it in is a free shortcut.
    text = EMAIL_RE.sub("<EMAIL>", text)
    text = URL_RE.sub("<URL>", text)
    text = DOMAIN_RE.sub("<URL>", text)
    text = mask_secrets(text)
    return re.sub(r"\s+", " ", text).strip()


STOPWORDS = set("""the a an and or but if of to in on at for with from by is are was were be been
am i you he she it we they me my your our their this that these those not no do does did have has
had will would can could should may please here there what when where who how why all any some
just so as up out about more than then now get got go""".split())


def mostly_english(text: str, min_ascii: float = 0.85, min_stopwords: float = 0.05) -> bool:
    """Drop non-English text and non-message junk (address lists, CSS, menus).
    The ASCII check alone misses Portuguese or Spanish written mostly in ASCII,
    so messages of 8+ words also need a few common English words."""
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < min_ascii:
        return False
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) >= 8 and sum(w in STOPWORDS for w in words) / len(words) < min_stopwords:
        return False
    return True


def n_words(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------- chunking

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def chunk_email(body: str, max_words: int = CHUNK_MAX_WORDS) -> list[str]:
    """Split an email body into message-sized chunks on sentence boundaries."""
    sentences = [s.strip() for s in SENT_SPLIT.split(body) if s and s.strip()]
    chunks, current = [], []
    for sent in sentences:
        words = sent.split()
        # very long "sentences" (no punctuation) get hard-wrapped
        while len(words) > max_words:
            if current:
                chunks.append(" ".join(current))
                current = []
            chunks.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if len(current) + len(words) > max_words and current:
            chunks.append(" ".join(current))
            current = []
        current.extend(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


QUOTED_REPLY = re.compile(
    r"(-{2,}\s*(Original Message|Mensaje original|Urspr\S*ngliche Nachricht|Message d'origine)\s*-{2,}"
    r"|^\s*(From|De|Von):\s.*$|^\s*>.*$|^\s*On .{5,80} wrote:\s*$)",
    re.I | re.M,
)


def strip_quoted_reply(body: str) -> str:
    """Drop forwarded/quoted text from legitimate emails (Enron-style headers)."""
    m = QUOTED_REPLY.search(body)
    return body[: m.start()] if m else body


# ---------------------------------------------------------------- loaders

def load_nazario(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["body"] = df["body"].fillna("").astype(str)
    df["subject"] = df["subject"].fillna("").astype(str)
    # The corpus was collected in one person's inbox (jose@monkey.org). Phishing
    # templates address him by name and domain ("Dear jose", "monkey.org Webmail"),
    # in ~19% of phishing chunks. A placeholder token would still mark phishing,
    # so the domain becomes <URL> (common in every source), the company-name use
    # of "Monkey" is dropped, and "jose" becomes an ordinary first name chosen per email.
    def swap_name(row_text, idx):
        name = FIRST_NAMES[idx % len(FIRST_NAMES)]
        return re.sub(r"\bjose\b", name, row_text, flags=re.I)
    for col in ["body", "subject"]:
        df[col] = (df[col].str.replace(r"[\w.+-]+@monkey\.org", "<EMAIL>", case=False, regex=True)
                          .str.replace(r"monkey\.org", "<URL>", case=False, regex=True)
                          .str.replace(r"\bmonkey\b ?", "", case=False, regex=True))
        df[col] = [swap_name(t, i) for i, t in zip(df.index, df[col])]
    placeholder = df["body"].str.contains("internal format of your mail folder", na=False)
    df = df[~placeholder]

    rows = []
    for idx, r in df.iterrows():
        label = "phishing" if r["label"] == 1 else "legit_email"
        body = r["body"] if label == "phishing" else strip_quoted_reply(r["body"])
        if n_words(body) < 5:
            continue
        # subject is often the strongest cue ("Account suspended") -> treat as its own message
        pieces = ([r["subject"]] if n_words(r["subject"]) >= MIN_WORDS else []) + chunk_email(body)
        for k, piece in enumerate(pieces):
            rows.append(dict(text=piece, source="nazario", source_label=label,
                             group_id=f"naz_{idx}", part=k))
    return pd.DataFrame(rows)


def load_sms(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            label, _, text = line.rstrip("\n").partition("\t")
            rows.append(dict(text=text, source="sms", source_label=label,
                             group_id=f"sms_{i}", part=0))
    return pd.DataFrame(rows)


def parse_dialog_cell(cell: str) -> list[str]:
    """The Kaggle CSV stores each dialogue as a printed numpy array of strings,
    with no commas and sometimes two utterances on one line. Read the string
    literals with Python's tokenizer instead of guessing with regex."""
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(cell).readline):
        if tok.type == tokenize.STRING:
            try:
                out.append(ast.literal_eval(tok.string))  # one string literal
            except (ValueError, SyntaxError):
                out.append(tok.string.strip("'\""))
    return out


DETOK = [
    (re.compile(r"\s+([.,!?;:%])"), r"\1"),      # "word ," -> "word,"
    (re.compile(r"\s*'\s*(s|t|re|ve|ll|d|m)\b", re.I), r"'\1"),  # "Let ' s" -> "Let's"
    (re.compile(r"\$\s+(\d)"), r"$\1"),
    (re.compile(r"([.!?])(?=[A-Z])"), r"\1 "),   # "right.But" -> "right. But"
]


def detokenize(text: str) -> str:
    """DailyDialog is pre-tokenized ("Say , Jim ,"). Undo it so spacing
    doesn't mark it as the 'normal chat' source."""
    text = text.translate(CURLY)  # "I ’ ll" -> "I ' ll", then fixed below
    for pat, rep in DETOK:
        text = pat.sub(rep, text)
    return text.strip()


def load_dailydialog(folder: Path) -> pd.DataFrame:
    rows = []
    for split in ["train", "validation", "test"]:
        df = pd.read_csv(folder / f"{split}.csv")
        for i, cell in enumerate(df["dialog"]):
            for k, utt in enumerate(parse_dialog_cell(cell)):
                rows.append(dict(text=detokenize(utt), source="dailydialog", source_label="chat",
                                 group_id=f"dd_{split}_{i}", part=k))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- dedup

def dedup_key(text: str) -> str:
    t = text.lower()
    t = re.sub(r"\d", "0", t)
    t = re.sub(r"[^a-z0<>]+", " ", t).strip()
    return hashlib.md5(t.encode()).hexdigest()


def near_dup_mask(texts: list[str]) -> list[bool]:
    """True = keep. Messages >= 8 words are compared with MinHash LSH on word
    3-grams; shorter ones rely on the exact-key pass."""
    lsh = MinHashLSH(threshold=NEAR_DUP_THRESHOLD, num_perm=64)
    keep = []
    for i, t in enumerate(texts):
        words = re.sub(r"[^a-z0-9<> ]+", " ", t.lower()).split()
        if len(words) < 8:
            keep.append(True)
            continue
        m = MinHash(num_perm=64)
        for j in range(len(words) - 2):
            m.update(" ".join(words[j:j + 3]).encode())
        if lsh.query(m):
            keep.append(False)
        else:
            lsh.insert(str(i), m)
            keep.append(True)
    return keep



def clean(raw: Path = RAW, out: Path = MESSAGES, force: bool = False):
    parts = [load_nazario(raw / "naz" / "Nazario_5.csv"), load_sms(raw / "sms" / "SMSSpamCollection"),
             load_dailydialog(raw / "dd")]
    df = pd.concat(parts, ignore_index=True)
    log = {"raw_messages": df.groupby("source_label").size().to_dict()}

    df["text"] = df["text"].map(normalize)
    df = df[df["text"].map(n_words) >= MIN_WORDS]
    df = df[df["text"].map(mostly_english)]
    log["after_cleaning"] = df.groupby("source_label").size().to_dict()

    # Exact duplicates (after lowercasing and digit masking). Shuffle first so
    # which copy survives isn't biased toward the first-loaded source.
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df["dkey"] = df["text"].map(dedup_key)
    df = df.drop_duplicates("dkey")
    log["after_exact_dedup"] = df.groupby("source_label").size().to_dict()

    df = df[near_dup_mask(df["text"].tolist())]
    log["after_near_dedup"] = df.groupby("source_label").size().to_dict()

    df["n_words"] = df["text"].map(n_words)
    df = df.sort_values(["source", "group_id", "part"]).reset_index(drop=True)
    df.insert(0, "msg_id", [f"m{i:06d}" for i in range(len(df))])
    df = df[COLUMNS]

    write_frozen(df, out, force)
    log["final_words_median_by_label"] = df.groupby("source_label")["n_words"].median().to_dict()
    log["final_groups_by_label"] = df.groupby("source_label")["group_id"].nunique().to_dict()
    (out.parent / "prepare_log.json").write_text(json.dumps(log, indent=2))
    print(f"{len(df):,} messages -> {out}")


# ---------------------------------------------------------------- sets

POOL_QUOTAS = {"phishing": 800, "spam": 450, "legit_email": 250, "ham": 250, "chat": 250}
TEST250_QUOTAS = {"phishing": 100, "spam": 105, "legit_email": 15, "ham": 15, "chat": 15}
TEST2_QUOTAS = {"phishing": 150, "legit_email": 30, "ham": 20, "chat": 20}  # + every unused spam message
MAX_PER_GROUP = {"phishing": 2}  # chunks per group; everything else: 1
NORMAL_HELDOUT = 1000            # ham and chat each, split into normal_val and normal_test
NORMAL2_PER_SOURCE = 500         # normal_test2: ham and chat each
N_FOLDS = 5


def _shingles(text: str) -> set:
    words = re.sub(r"[^a-z0-9<> ]+", " ", str(text).lower()).split()
    return {" ".join(words[i:i + 3]) for i in range(len(words) - 2)}


def find_pilot_groups(msgs: pd.DataFrame, pilot_texts) -> set:
    """Groups holding a pilot message or a near-copy of one (a rerun of the cleaning can keep a different copy of
    a duplicate, so exact text alone is not enough)."""
    pilot_keys = {dedup_key(t) for t in pilot_texts}
    pilot_sh = [s for s in (_shingles(t) for t in pilot_texts) if len(s) >= 6]
    groups = set(msgs.loc[msgs.text.isin(set(pilot_texts)) | msgs.text.map(dedup_key).isin(pilot_keys), "group_id"])
    for text, group in zip(msgs.text, msgs.group_id):
        sh = _shingles(text)
        if len(sh) >= 6 and any(len(sh & p) / len(sh | p) >= NEAR_DUP_THRESHOLD for p in pilot_sh):
            groups.add(group)
    return groups


def sample_by_source(msgs: pd.DataFrame, quotas: dict) -> pd.DataFrame:
    """Per source label: shuffle (seed 8), keep at most MAX_PER_GROUP chunks of each group, take the quota."""
    parts = []
    for label, n in quotas.items():
        g = msgs[msgs.source_label == label]
        g = g.sample(frac=1, random_state=SEED).groupby("group_id").head(MAX_PER_GROUP.get(label, 1))
        if len(g) < n:
            raise SystemExit(f"Only {len(g)} available {label} messages, quota is {n}.")
        parts.append(g.head(n))
    return pd.concat(parts)


def stratify_key(row) -> str:
    for sig in ["too_good_to_be_true", "gift_offer", "info_request", "urgency", "fake_authority"]:  # rarest first
        if row[sig]:
            return sig
    return "none_" + row["source_label"]


def make_pool(available: pd.DataFrame) -> pd.DataFrame:
    pool = label_frame(sample_by_source(available, POOL_QUOTAS))
    strat = pool.apply(stratify_key, axis=1)
    # 10 grouped, stratified folds: fold 0 = test, fold 1 = validation, the rest = train
    pool["split"] = "train"
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(sgkf.split(pool, strat, pool["group_id"])):
        if k < 2:
            pool.iloc[idx, pool.columns.get_loc("split")] = "test" if k == 0 else "val"
    # round 2: 5 cross-fitting folds over train + val, grouped, stratified by source
    tv = pool[pool.split != "test"]
    pool["fold"] = pd.array([pd.NA] * len(pool), dtype="Int64")
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(cv.split(tv, tv.source_label, tv.group_id)):
        pool.loc[tv.index[idx], "fold"] = k
    return pool


def write_frozen(df: pd.DataFrame, path: Path, force: bool):
    """Write a data file; refuse to change one that exists (its msg_ids carry labels and scores)."""
    text = df.to_csv(index=False, lineterminator="\n")
    if path.exists() and path.read_text(encoding="utf-8").replace("\r\n", "\n") != text and not force:
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        new = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
        if old.shape == new.shape and list(old.columns) == list(new.columns):
            what = ", ".join(f"{c} ({n} rows)" for c, n in (old != new).sum().items() if n)
        else:
            what = f"shape {old.shape} -> {new.shape}"
        import sklearn
        raise SystemExit(f"{path} exists and would change: {what}. Nothing was written. The committed sets were drawn "
                         f"with scikit-learn >= 1.8 (its grouped fold splitter shuffles differently before 1.8; "
                         f"this machine has {sklearn.__version__}). Use --force only if nothing depends on the file.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def split(messages: Path = MESSAGES, out: Path = SPLITS, force: bool = False):
    msgs = pd.read_csv(messages)
    pilot = find_pilot_groups(msgs, pd.read_csv(PILOT)["text"].tolist())
    pool = make_pool(msgs[~msgs.group_id.isin(pilot)])

    used = set(pool.group_id) | pilot  # held-out normal messages, one per unused group
    normal = msgs[msgs.source_label.isin(["ham", "chat"]) & ~msgs.group_id.isin(used)]
    normal = normal.sample(frac=1, random_state=SEED).groupby("group_id").head(1)
    normal = normal.groupby("source_label").head(NORMAL_HELDOUT).sample(frac=1, random_state=SEED)
    half = len(normal) // 2
    normal_val, normal_test = normal.iloc[:half], normal.iloc[half:]

    # test sets: unused groups only, picked by source alone (no rule or model scores), shuffled
    groups = {"pool": set(pool.group_id), "normal_val": set(normal_val.group_id),
              "normal_test": set(normal_test.group_id), "pilot": pilot}
    free = msgs[~msgs.group_id.isin(set().union(*groups.values()))]
    test250 = sample_by_source(free, TEST250_QUOTAS).sample(frac=1, random_state=SEED)[COLUMNS]
    groups["test250"] = set(test250.group_id)
    free = msgs[~msgs.group_id.isin(set().union(*groups.values()))]
    quotas2 = dict(TEST2_QUOTAS, spam=int(free[free.source_label == "spam"].group_id.nunique()))
    test2 = sample_by_source(free, quotas2).sample(frac=1, random_state=SEED)[COLUMNS]
    rest = free[~free.group_id.isin(set(test2.group_id))]
    normal2 = sample_by_source(rest, {"ham": NORMAL2_PER_SOURCE, "chat": NORMAL2_PER_SOURCE})
    normal2 = normal2.sample(frac=1, random_state=SEED)[COLUMNS]

    sets = {"pool": pool, "normal_val": normal_val, "normal_test": normal_test, "test250": test250,
            "test2": test2, "normal_test2": normal2}
    names = list(sets)
    for i, a in enumerate(names):  # no group in two sets, none from the pilot
        assert not set(sets[a].group_id) & pilot, a
        for b in names[i + 1:]:
            assert not set(sets[a].group_id) & set(sets[b].group_id), (a, b)
    assert pool.groupby("group_id").split.nunique().max() == 1
    assert pool.dropna(subset=["fold"]).groupby("group_id").fold.nunique().max() == 1

    out.mkdir(parents=True, exist_ok=True)
    for name, df in sets.items():
        write_frozen(df, out / f"{name}.csv", force)
    summary = {
        "pool_by_source": pool.source_label.value_counts().to_dict(),
        "pool_split_sizes": pool.split.value_counts().to_dict(),
        "pool_keyword_positives_by_split": {s: pool[pool.split == s][TRAINED].sum().astype(int).to_dict()
                                            for s in ["train", "val", "test"]},
        "fold_sizes": {int(k): int(v) for k, v in pool.fold.value_counts().sort_index().items()},
        "pilot_groups_excluded": len(pilot),
        **{name: {"n": len(df), "by_source": df.source_label.value_counts().to_dict(),
                  "keyword_rule_positives_estimate": label_frame(df)[TRAINED].sum().astype(int).to_dict()}
           for name, df in sets.items() if name != "pool"},
    }
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2, default=int))
    print(", ".join(f"{k} {len(v):,}" for k, v in sets.items()), "->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["clean", "split", "all"])
    ap.add_argument("--force", action="store_true", help="overwrite data files that would change")
    args = ap.parse_args()
    if args.step in ("clean", "all"):
        clean(force=args.force)
    if args.step in ("split", "all"):
        split(force=args.force)


if __name__ == "__main__":
    main()
