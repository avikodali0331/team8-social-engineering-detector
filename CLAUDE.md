# Social Engineering Detector in Short Messages · Team 8

NLP course project (Rutgers, fall 2026) by Avi Kodali and Vatsal Malkari.
Multi-label text classification: flag which of 8 scam signals a short message shows,
for a human reviewer, while keeping false alarms on normal chat under 2%.

## Deadlines
| Date | Deliverable |
|---|---|
| Nov 18 | Interim presentation + 3-minute video ("at least one model trained") |
| Dec 2 | Cohort report |
| Dec 9 | 8-minute presentation; every member presents core experimental work |
| TBA | Code review / demo to TA (individual points) |
| Dec 13 | Report (8–10 pages, 11–12 pt, 1.5 spacing) + code; Team # and both names on everything |

Report rules: don't describe architectures covered in class (lose points); describe how we used them.
Must summarize at least one paper (planned: Yin, Hay & Roth, EMNLP 2019, zero-shot text classification).

## Signals
- **Trained (keyword-rule labels):** urgency, fake_authority, info_request, gift_offer, too_good_to_be_true
- **Probe-only (zero-shot test, no training labels):** age_probing, secrecy, platform_migration

Core labeling rule: a signal counts only when the message uses it to get the reader to do something
for the sender (click, pay, reply with info, keep quiet, move apps). Full definitions and borderline
rulings: Annotation Guide v1 — https://claude.ai/artifact/JyUPpzQksBHU8HSV4Rq1sz
Project board (timeline, owners): https://claude.ai/artifact/PwYcyC3W9uYCaQnVdkLkmT

## Methods (from the submitted declaration)
1. Keyword rules (baseline 1) — `src/keyword_rules.py`
2. One-vs-rest logistic regression on TF-IDF (baseline 2) — `src/train_lr.py`
3. Zero-shot Qwen2.5-1.5B-Instruct: one prompt per signal, score = P("Yes") vs P("No") on the next token
4. Few-shot: same model, 5–10 examples per signal from the training split
5. LoRA fine-tune of Qwen2.5-1.5B (r=16, α=32, attention projections) + classification head for the
   5 trained signals, BCEWithLogitsLoss, Colab T4. Probe-only signals use methods 3–4 only.

Thresholds (all score-based methods), tuned on validation only: best F1 with precision ≥ 0.80, then
raise thresholds until ≤ 2% of held-out normal messages are flagged (keep the 2% cap if both can't hold).

## Data
Raw zips in `data/raw/` (unzip each into `data/raw/naz`, `data/raw/sms`, `data/raw/dd`):
Nazario_5 (3,065 emails: 1,565 phishing / 1,500 legit; Kaggle file also has TREC07, unused),
UCI SMS Spam Collection (5,574: 747 spam / 4,827 ham), DailyDialog (102,979 utterances, 13,118 dialogues).

`src/prepare_data.py` → `data/processed/messages.csv`: 92,686 messages
(phishing 4,712 · legit email 5,593 · spam 561 · ham 4,415 · chat 77,405).
Columns: msg_id, text, source, source_label, group_id, n_words.

Cleaning decisions and why (keep them; each removes a shortcut that identifies the source):
- Emails → `<EMAIL>`, links and bare domains → `<URL>`. Nazario was collected in one inbox
  (jose@monkey.org); its address/domain appeared in ~38% of phishing, the name in ~19% of phishing
  chunks. The name is swapped for an ordinary first name; the company-name "Monkey" is dropped.
- Unicode NFKC, zero-width chars removed, curly quotes → straight. DailyDialog's tokenized spacing
  ("Say , Jim", "I ' ll") is undone.
- Non-English text and junk (address lists, CSS) dropped via ASCII ratio + English stopword ratio.
- Quoted replies cut from legit emails. Emails split into ≤60-word chunks; subject is its own message.
- Exact + near-duplicates removed (MinHash LSH, 0.8). TREC07 is off (lowercased, no punctuation).
- Phone numbers are kept: they are real spam cues.

## Splits — `src/build_splits.py` → `data/splits/`
- `pool.csv`: 2,000 messages (800 phishing, 450 spam, 250 legit, 250 ham, 250 chat), keyword-labeled,
  `split` column = train 1,600 / val 200 / test 200. Grouped by `group_id` (chunks of one email or
  dialogue never cross splits), stratified by signal.
- `normal_val.csv` / `normal_test.csv`: 1,000 + 1,000 held-out SMS ham + DailyDialog for false alarms.
- The 30 pilot messages (`annotation/`) and their whole groups are excluded from everything.

## Rules that must not be broken
- Never tune keyword rules, thresholds, or anything else on the 250 hand-labeled messages: they are
  the primary test set. Refine rules on the pilot and pool spot checks; measure on the 250 once.
- Always split by `group_id`, never by message.
- Each test set is used once, after thresholds are frozen on validation.
- The 250 hand-labeled set, the 60 double-labeled kappa set and the 50 probes must be disjoint from
  the pool, the normal sets and the pilot.
- If the cleaning changes, rerun all three scripts; msg_ids shift, so match pilot messages by text.

## Status (Nov 17)
Done: cleaning, keyword rules v1, pool + splits, LR baseline.
LR on the 200-message keyword test split: macro P 0.87 / R 0.48 / F1 0.59; micro F1 0.61;
false alarms on 1,000 held-out normal messages: LR 0.1%, rules 0.5%. Train log loss ~0.02 vs val
~0.08–0.17 (overfitting). An earlier sample gave macro F1 0.66: with 12–21 positives per signal the
test split is noisy. On the keyword split the rules score perfectly by construction; compare methods
on the hand-labeled set. The LR often catches real signals the rules miss ("enter the link below: Login").

Not started: pilot labeling (30 messages, both, independently) → freeze guide → sample 250 hand-label
set with source quotas (≥25 positives per trained signal) → label 60 overlap first + Cohen's kappa →
remaining 190 (LLM pre-label, human-verified) → 50 probes (Vatsal) → zero-shot → few-shot → LoRA.

Known limitations for the report: phishing emails date 2015–2022 but legit emails 1992–2008 (era
vocabulary confound); keyword labels encode the rules' bias; small test sets; DailyDialog is scripted.

## First task in Claude Code: make this a GitHub repo
This folder isn't a git repository yet. Create a **private** repo (the datasets' licenses, e.g.
DailyDialog's CC BY-NC-SA, are fine for coursework but shouldn't be republished publicly), then give
Vatsal access:
```powershell
git init -b main; git add .; git commit -m "Baseline pipeline: cleaning, keyword rules, splits, TF-IDF LR"
gh repo create team8-social-engineering-detector --private --source . --push
gh repo edit --add-collaborator <Vatsal's GitHub username>   # or: Settings > Collaborators
```
Delete this section once the repo exists.

## Commands (Windows PowerShell, from the project folder)
```powershell
python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt
Expand-Archive data\raw\nazario5_trec07.zip data\raw\naz; Expand-Archive data\raw\smsspamcollection.zip data\raw\sms; Expand-Archive data\raw\dailydialog.zip data\raw\dd
$env:PYTHONPATH="src"
python src\prepare_data.py --nazario data\raw\naz\Nazario_5.csv --sms data\raw\sms\SMSSpamCollection --dailydialog data\raw\dd --out data\processed\messages.csv
python src\build_splits.py --messages data\processed\messages.csv --pilot annotation\pilot_sample_labeling.csv --out data\splits
python src\train_lr.py --splits data\splits --out results
```
All steps use seed 8; reruns are identical.
