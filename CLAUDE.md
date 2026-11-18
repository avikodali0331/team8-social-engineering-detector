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
- Exact + near-duplicates removed (MinHash LSH, 0.8). TREC07 not used (lowercased, no punctuation).
- Phone numbers are kept: they are real spam cues.

## Splits — `src/build_splits.py` → `data/splits/`
- `pool.csv`: 2,000 messages (800 phishing, 450 spam, 250 legit, 250 ham, 250 chat), keyword-labeled,
  `split` column = train 1,600 / val 200 / test 200. Grouped by `group_id` (chunks of one email or
  dialogue never cross splits), stratified by signal.
- `normal_val.csv` / `normal_test.csv`: 1,000 + 1,000 held-out SMS ham + DailyDialog for false alarms.
- The 30 pilot messages (`annotation/`) and their whole groups are excluded from everything.
- `test250.csv` (`src/sample_test250.py`): the primary test set, 250 messages from unused groups
  (phishing 100, all 105 remaining spam, legit 15, ham 15, chat 15), picked by source only (no rule or
  model scores, so it doesn't favor the rules), shuffled. Keyword-rule estimate of positives: URG 42,
  AUTH 28, INFO 21, GIFT 29, TGTBT 25; the rules miss many real info requests, so app labels should
  give more. If a signal ends < 25 after labeling, top up with unused phishing before any method is scored.
  Refuses to overwrite once it exists (`--force`).

## Labeling plan — `src/llm_label.py` (decided Nov 18)
Claude and ChatGPT only make labels (they stand in for annotators); they are never one of the compared
methods. Qwen is the model under study and trains/tunes on the pool.
Labeling is done in the Claude and ChatGPT apps (Plus accounts, no API spend): `batches` makes
paste-ready batches of 25, each carrying the full guide (`annotation/llm_guide.md`, a copy of the
Annotation Guide) + the reply format + the messages, and a short `project_instructions.md` (ChatGPT caps
project instructions at 8,000 characters; batch messages have no limit, so the guide goes there).
Each app gets a Project with those instructions (strongest model, memory and custom instructions off);
one new chat per batch; replies saved as `replies/<app>/batch_NN.txt`; `parse` checks them and lists
batches to redo. Record both model names in the run's `run_meta.json`.
Consensus = both apps say 1 or both say 0; anything else is blank and goes to a person.
1. Pilot (30): apps label it; Avi and Vatsal review the labels together. Every disagreement (with the
   apps or between them) becomes a ruling in the guide's decision log. Freeze the guide, refresh
   `llm_guide.md`; a guide change needs a new `--run` folder (`parse` warns if the guide changed).
2. Pool (2,000): keeps its keyword labels for training (no app labeling: ~160 batches is too much hand
   work). Optional later: relabel the 200 validation messages in the apps (`merge --pool-out`,
   `train_lr.py --pool`).
3. Blind check (60 of the 250): `sheets` makes one pre-filled sheet per person (all 0; type 1 where a
   signal is present; clear the cell if unsure). Each labels alone, before anyone opens app output for
   the 250. Then: human–human kappa (`agreement`), settle differences into `check60_final.csv`, and
   measure consensus accuracy against it (`agreement` vs the 250's `consensus.csv`).
4. Other 190: consensus labels kept; one person decides each row of `review.csv` (rows needing review,
   check set excluded). If consensus matches the settled labels < 90% on a signal in step 3, check that
   signal on all 190.
5. Report: "consensus labels from Claude (<model>) and ChatGPT (<model>), labeled in the chat apps in
   batches of 25 with fixed instructions, human-adjudicated disagreements, validated on 60 independently
   double-labeled messages". Give kappa, consensus accuracy and share adjudicated; also score every
   method on the 60 alone as a check that LLM-made test labels don't favor the Qwen methods.

## Rules that must not be broken
- Never tune keyword rules, thresholds, prompts, or anything else on the 250 test messages: they are
  the primary test set. Refine rules on the pilot and pool spot checks; measure on the 250 once.
- Always split by `group_id`, never by message.
- Each test set is used once, after thresholds are frozen on validation.
- The 60 blind-check messages are labeled by both people before anyone looks at app labels for the 250.
- The 250 test set (which contains the 60 check set) and the 50 probes must be disjoint from the pool,
  the normal sets and the pilot.
- If the cleaning changes, rerun all four scripts (prepare, splits, test250, LR); msg_ids shift, so match pilot messages by text.

## Status (Nov 17)
Done: cleaning, keyword rules v1, pool + splits, LR baseline.
LR on the 200-message keyword test split: macro P 0.87 / R 0.48 / F1 0.59; micro F1 0.61;
false alarms on 1,000 held-out normal messages: LR 0.1%, rules 0.5%. Train log loss ~0.02 vs val
~0.08–0.17 (overfitting). An earlier sample gave macro F1 0.66: with 12–21 positives per signal the
test split is noisy. On the keyword split the rules score perfectly by construction; compare methods
on the 250 test set. The LR often catches real signals the rules miss ("enter the link below: Login").

Built Nov 18: `src/llm_label.py` (app workflow) + `annotation/llm_guide.md`.

Pilot done Nov 18 (`data/llm_labels/pilot`, made with the guide before the 3 rulings below and with the
guide in the project instructions, so `parse` warns there; that is expected). Claude and ChatGPT agreed
on 27/30 messages (kappa 1.00 URG/INFO/GIFT, 0.90 AUTH; no TGTBT or probe-only positives). The 3
disagreements became rulings (AUTH brand notice, GIFT incoming-payment subject, TGTBT prize-draw entry),
added to the guide doc's decision log and `llm_guide.md`. Models: Claude Opus 5.5 (High effort), GPT-6 Thinking (High).

Guide frozen after the pilot rulings. 250 test set sampled Nov 18 (`data/splits/test250.csv`).

Not started (in order): blind-label 60 (`sheets`), kappa,
settle → apps label the 250 → adjudicate `review.csv` (190) → assemble final test labels (not written
yet) → 50 probes (Vatsal) → zero-shot → few-shot → LoRA.

Known limitations for the report: phishing emails date 2015–2022 but legit emails 1992–2008 (era
vocabulary confound); keyword labels encode the rules' bias; small test sets; DailyDialog is scripted.

## Commands (Windows PowerShell, from the project folder)
```powershell
python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt
Expand-Archive data\raw\nazario5_trec07.zip data\raw\naz; Expand-Archive data\raw\smsspamcollection.zip data\raw\sms; Expand-Archive data\raw\dailydialog.zip data\raw\dd
$env:PYTHONPATH="src"
python src\prepare_data.py --nazario data\raw\naz\Nazario_5.csv --sms data\raw\sms\SMSSpamCollection --dailydialog data\raw\dd --out data\processed\messages.csv
python src\build_splits.py --messages data\processed\messages.csv --pilot annotation\pilot_sample_labeling.csv --out data\splits
python src\sample_test250.py --messages data\processed\messages.csv --splits data\splits --pilot annotation\pilot_sample_labeling.csv
python src\train_lr.py --splits data\splits --out results
# App labeling: batches -> paste into the apps, save replies -> parse (repeat until clean) -> merge
python src\llm_label.py batches --input annotation\pilot_sample_labeling.csv --run data\llm_labels\pilot
python src\llm_label.py parse --run data\llm_labels\pilot
python src\llm_label.py merge --input annotation\pilot_sample_labeling.csv --run data\llm_labels\pilot
# 250 test set: blind sheets are filled before anyone opens the app labels below
python src\llm_label.py sheets --input data\splits\test250.csv --n 60 --names avi vatsal --out annotation\check60
python src\llm_label.py agreement --a annotation\check60_avi.csv --b annotation\check60_vatsal.csv
python src\llm_label.py batches --input data\splits\test250.csv --run data\llm_labels\test250
python src\llm_label.py parse --run data\llm_labels\test250
python src\llm_label.py merge --input data\splits\test250.csv --run data\llm_labels\test250 --exclude annotation\check60_avi.csv
python src\llm_label.py agreement --a annotation\check60_final.csv --b data\llm_labels\test250\consensus.csv
```
All steps use seed 8; reruns are identical.
