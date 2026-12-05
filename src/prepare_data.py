r"""
Social Engineering Detector (Team 8): load, clean, and unify the source datasets.

Output: one table of short messages with columns
    msg_id, text, source, source_label, group_id, n_words

    source        nazario | sms | dailydialog
    source_label  phishing | legit_email | spam | ham | chat
    group_id      the original email / dialogue / SMS the message came from.
                  Split by group_id so chunks of one email never land in both
                  train and test.

Usage (from the project folder):
    python src/prepare_data.py --nazario data/raw/naz/Nazario_5.csv --sms data/raw/sms/SMSSpamCollection \
        --dailydialog data/raw/dd --out data/processed/messages.csv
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


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nazario", type=Path, required=True)
    ap.add_argument("--sms", type=Path, required=True)
    ap.add_argument("--dailydialog", type=Path, required=True, help="folder with train/validation/test.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    parts = [load_nazario(args.nazario), load_sms(args.sms), load_dailydialog(args.dailydialog)]
    df = pd.concat(parts, ignore_index=True)
    log = {"raw_messages": df.groupby("source_label").size().to_dict()}

    df["text"] = df["text"].map(normalize)
    df = df[df["text"].map(n_words) >= MIN_WORDS]
    df = df[df["text"].map(mostly_english)]
    log["after_cleaning"] = df.groupby("source_label").size().to_dict()

    # Exact duplicates (after lowercasing and digit masking). Shuffle first so
    # which copy survives isn't biased toward the first-loaded source.
    df = df.sample(frac=1, random_state=8).reset_index(drop=True)
    df["dkey"] = df["text"].map(dedup_key)
    df = df.drop_duplicates("dkey")
    log["after_exact_dedup"] = df.groupby("source_label").size().to_dict()

    df = df[near_dup_mask(df["text"].tolist())]
    log["after_near_dedup"] = df.groupby("source_label").size().to_dict()

    df["n_words"] = df["text"].map(n_words)
    df = df.sort_values(["source", "group_id", "part"]).reset_index(drop=True)
    df.insert(0, "msg_id", [f"m{i:06d}" for i in range(len(df))])
    df = df[["msg_id", "text", "source", "source_label", "group_id", "n_words"]]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    log["final_words_median_by_label"] = df.groupby("source_label")["n_words"].median().to_dict()
    log["final_groups_by_label"] = df.groupby("source_label")["group_id"].nunique().to_dict()
    (args.out.parent / "prepare_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
