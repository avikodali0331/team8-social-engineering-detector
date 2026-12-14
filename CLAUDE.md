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
2. One-vs-rest logistic regression on TF-IDF (baseline 2) — `src/lr.py`
3. Zero-shot Qwen2.5-1.5B-Instruct: one prompt per signal, score = P("Yes") vs P("No") on the next token
4. Few-shot: same model, 5–10 examples per signal from the training split
5. LoRA fine-tune of Qwen2.5-1.5B (r=16, α=32, attention projections) + classification head for the
   5 trained signals, BCEWithLogitsLoss, Colab T4. Probe-only signals use methods 3–4 only.

Thresholds (all score-based methods), tuned on validation only: best F1 with precision ≥ 0.80, then
raise thresholds until ≤ 2% of held-out normal messages are flagged (keep the 2% cap if both can't hold).
Since Nov 30 the precision/F1 step (and LR's C, LoRA's epoch) uses the apps' consensus labels for pool val
(`--val-labels data/llm_labels/poolval/consensus.csv`), not the keyword labels; see Status.

## Code layout (since Dec 11; the Status history below names the old scripts)
One pipeline, four stages, driven by `src/experiment.py` (every method of both rounds is one entry of `METHODS`;
every step skips saved work). Colab: `notebooks/pipeline.ipynb` runs it top to bottom. The earlier per-round notebooks
(01–04) were removed Dec 13 (in git history before then).
| File | What it does | Replaced (Dec 11) |
|---|---|---|
| `common.py` | signal names, set loading, labels, threshold search + 2% cap, metrics, group bootstrap | shared helpers |
| `keyword_rules.py` | rules v2 (frozen): baseline 1 and the keyword training labels | unchanged |
| `data.py` | `clean` (corpora → messages.csv), `split` (pool with `fold` column, normal sets, test250, test2, normal_test2; never changes an existing set) | prepare_data, build_splits, sample_test250, sample_test2, round2_labels (folds) |
| `labels.py` | `batches` (app prompts), `build` (replies → consensus, check60_final, test*_final, `data/labels/pool_app.csv`, kappa tables) | llm_label, assemble_test_labels, label_agreement, pooltrain_labels check, round2_labels |
| `fewshot.py` | round-1 examples; round-2 candidate sheet (checked by hand) and frozen examples | build_fewshot, build_fewshot_r2 |
| `lr.py` | TF-IDF + LR; C by held-out AP (round 1: pool val; round 2: 5 folds + refit) | train_lr, round2_lr |
| `prompting.py` | zero-/few-shot yes/no scoring with Qwen (probability or log-odds) | qwen_prompt score |
| `lora.py` | LoRA / QLoRA + classification head; epoch by held-out AP (round 1: pool val; round 2: 5 folds + refit) | train_lora, round2_tune pick-epoch |
| `tune.py` | the threshold policy (floor 0.80 in round 1; floor chosen by cross-fitting in round 2; then the 2% cap) | qwen_prompt tune, round2_tune tune |
| `evaluate.py` | all results tables with paired group-bootstrap intervals → `results/tables/` | score_baselines, bootstrap_ci, round2_report, round2_analysis, qwen_prompt evaluate |
| `figures.py` | the report's two figures (fig1 data, fig2 training) + tables.md → `report/figures/` | data_report, results_report, round2_report figures |
| `demo.py` | code-review demo: saved models + frozen round-2 thresholds label test messages and probes (`--lora`, `--probes 7b\|1.5b`, `--text`); compares live with saved test scores | new (Dec 13) |
| `experiment.py` | the METHODS registry and the stages `data`, `validate`, `test`, `report`, `list` | notebooks 01–04 cell logic |
Results: `results/<method>/` (`thresholds_r1.json` / `thresholds_r2.json`, `scores_<set>.csv`, `timing.json`; LR
`lr_log.json`; LoRA `fold<k>/` held-out scores per epoch + `train_log.json`, `epochs.json`, `refit/`, `adapter/`).
Round-1 and round-2 zero-shot 1.5B share `results/zeroshot15` (same model and prompt, two tunings). Dropped as one-off
or superseded: app-reply clipboard `collect`, blank-sheet `sheets`, `settle` sheet maker, `pooltrain_labels input`,
the `.jsonl` parse dumps, the pool-test keyword evaluation, `data/round2/` (now `data/labels/pool_app.csv` + `fold`).

## Data
Raw zips in `data/raw/` (unzip each into `data/raw/naz`, `data/raw/sms`, `data/raw/dd`):
Nazario_5 (3,065 emails: 1,565 phishing / 1,500 legit; Kaggle file also has TREC07, unused),
UCI SMS Spam Collection (5,574: 747 spam / 4,827 ham), DailyDialog (102,979 utterances, 13,118 dialogues).

`src/data.py clean` → `data/processed/messages.csv`: 92,691 messages
(phishing 4,710 · legit email 5,595 · spam 563 · ham 4,418 · chat 77,405). Rebuilt Nov 25; the Nov 18
interim slides used the earlier build (92,686).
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
- HTML entities decoded and leftover HTML tags stripped (Nov 25). The SMS corpus's placeholders
  (`&lt;#&gt;` in 192 ham messages and no other source, `<DECIMAL>`, `<TIME>`) become ordinary values.
  Typed-out credentials ("PASSWORD: …", "User Id is: …") are masked as `<SECRET>`.

## Splits — `src/data.py split` → `data/splits/`
- `pool.csv`: 2,000 messages (800 phishing, 450 spam, 250 legit, 250 ham, 250 chat), keyword-labeled,
  `split` column = train 1,599 / val 200 / test 201. Grouped by `group_id` (chunks of one email or
  dialogue never cross splits), stratified by signal. Rules-v2 positives in train: URG 177, AUTH 233,
  INFO 148, GIFT 116, TGTBT 89.
- `normal_val.csv` / `normal_test.csv`: 1,000 + 1,000 held-out SMS ham + DailyDialog for false alarms.
- The 30 pilot messages (`annotation/`) and their whole groups are excluded from everything. They are
  matched by text, dedup key or near-duplicate (`find_pilot_groups`), because a rerun of the cleaning can
  keep a different copy of a duplicate (one pilot spam did; 31 groups are excluded). The pilot's own
  msg_ids (in `annotation/` and `data/llm_labels/pilot`) are from the Nov 17 build.
- `test250.csv` (`src/sample_test250.py`): the primary test set, 250 messages from 244 unused groups
  (phishing 100, all 105 remaining spam, legit 15, ham 15, chat 15), picked by source only (no rule or
  model scores, so it doesn't favor the rules), shuffled. Resampled Nov 25 after the rebuild, before any
  labeling. Rules-v2 estimate of positives: URG 45, AUTH 31, INFO 23, GIFT 22, TGTBT 24. The rules
  under-count, so app labels should give more. If a signal ends < 25 after labeling, top up with unused
  phishing before any method is scored (no spam is left). Refuses to overwrite once it exists (`--force`).
- `test2.csv` + `normal_test2.csv` (`src/sample_test2.py`, round 2, Dec 8): a fresh test set, 222 messages from 205
  groups unused anywhere (pool, normal sets, the 250, pilot): phishing 150, legit 30, ham 20, chat 20, and the only 2
  unused spam. Same rules as the 250 (source only, shuffled, no overwrite). Rules-v2 estimate: URG 43, AUTH 48, INFO 25,
  GIFT 3, TGTBT 1, so it measures URG/AUTH/INFO only; GIFT/TGTBT stay on the 250. normal_test2: 500 ham + 500 chat,
  one per unused group, for the false-alarm rate.

## Labeling plan — `src/labels.py` (was llm_label.py; decided Nov 18)
Claude and ChatGPT only make labels (they stand in for annotators); they are never one of the compared
methods. Qwen is the model under study and trains/tunes on the pool.
Labeling is done in the Claude and ChatGPT apps (Plus accounts, no API spend): `batches` makes
paste-ready batches of 25, each carrying the full guide (`annotation/llm_guide.md`, a copy of the
Annotation Guide) + the reply format + the messages, and a short `project_instructions.md` (ChatGPT caps
project instructions at 8,000 characters; batch messages have no limit, so the guide goes there).
Each app gets a Project with those instructions (strongest model, memory and custom instructions off);
one new chat per batch; replies saved as `replies/<app>/batch_NN.txt`; `parse` checks them and lists
batches to redo. Since Dec 8 `collect --run <run> --app <app>` does the saving: it puts the next batch on the
Windows clipboard and saves the reply copied with the app's Copy button under the right name (matched by msg_id;
a reply split over several messages is joined; a clean saved reply is never replaced by an incomplete one; a redo
keeps the old reply as `batch_NN.prev.txt`). The instructions and batches are unchanged. Record both model names in the run's `run_meta.json`.
Consensus = both apps say 1 or both say 0; anything else is blank and goes to a person.
1. Pilot (30): apps label it; Avi and Vatsal review the labels together. Every disagreement (with the
   apps or between them) becomes a ruling in the guide's decision log. Freeze the guide, refresh
   `llm_guide.md`; a guide change needs a new `--run` folder (`parse` warns if the guide changed).
2. Pool (2,000): keeps its keyword labels for training (no app labeling: ~160 batches is too much hand
   work). Done Nov 30 for the 200 validation messages (`data/llm_labels/poolval`), used via `--val-labels`
   (blank consensus cells left out, no human review). The older route (`merge --pool-out`,
   `train_lr.py --pool`) was never used and was removed Dec 5.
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
- If the cleaning changes, rerun all four scripts (prepare, splits, test250, LR) and remake the blank
  sheets; msg_ids shift. Never once the 250 is being labeled.
- Keyword rules are frozen at v2 (`annotation/rules_changelog.md`); no changes after labeling starts.

## Status (Nov 30)
Done: cleaning, keyword rules v2, pool + splits, LR baseline, 250 test set, blank blind sheets.
LR (rules-v2 labels) on the 201-message keyword test split: macro P 0.85 / R 0.59 / F1 0.66; micro
F1 0.70; false alarms on 1,000 held-out normal messages: LR 0.1%, rules 0.3%. Train log loss
~0.02–0.04 vs val ~0.05–0.24 (overfitting). With 11–32 positives per signal the split is noisy.
On the keyword split the rules score perfectly by construction; compare methods on the 250 test set.
(Nov 18 interim numbers, from rules v1 and the earlier build: macro F1 0.59, rules 0.5% false alarms.)
Side experiment parked on local branch `experiment/large-train` (LR on 81k keyword-labeled messages;
built on the old data, rerun before using).

Built Nov 18: `src/llm_label.py` (app workflow) + `annotation/llm_guide.md`.

Pilot done Nov 18 (`data/llm_labels/pilot`, made with the guide before the 3 rulings below and with the
guide in the project instructions, so `parse` warns there; that is expected). Claude and ChatGPT agreed
on 27/30 messages (kappa 1.00 URG/INFO/GIFT, 0.90 AUTH; no TGTBT or probe-only positives). The 3
disagreements became rulings (AUTH brand notice, GIFT incoming-payment subject, TGTBT prize-draw entry),
added to the guide doc's decision log and `llm_guide.md`. Models: Claude Opus 5.5 (High effort), GPT-6 Thinking (High).

Guide frozen after the pilot rulings. Nov 25 rebuild: cleaning fix (HTML, SMS placeholders,
credentials) + rules v2, then splits, 250 test set, LR and blank sheets remade. Data and rules frozen.

Built Nov 25: `src/qwen_prompt.py` (methods 3–4). One yes/no prompt per message and signal, built from
the guide's core rule + that signal's definition (no examples; few-shot will add them via
`build_messages(examples=...)`). Score = P(Yes)/(P(Yes)+P(No)) on the first answer token. `score` →
`results/<method>/scores_<set>.csv`; `tune` → `thresholds.json` (trained signals: the LR policy on pool
val; probe-only signals start at 0.5, then all 8 capped jointly at 2% on normal_val); `evaluate` scores one set with frozen thresholds. Runs on the local RTX
2060 (6 GB): Qwen2.5-0.5B scores ~35 prompts/s in fp16; batched = unbatched within 0.006; greedy answers
match score > 0.5 on 12/12.
A local 1.5B zero-shot validation run (Nov 25, RTX 2060) was discarded on Nov 29; all Qwen runs are done on
Colab. What it showed, to check against the Colab run: the model says Yes too often, so thresholds end
near 1 (0.95–0.999) and each method's sets must be scored on the same hardware and dtype.
LLM deps: `requirements-llm.txt` (CUDA torch from the PyTorch index, then transformers, accelerate, peft).

Decided Nov 27: the whole experiment runs on Colab (Pro), in three notebooks in `notebooks/`. Each clones the
private repo with a `GITHUB_TOKEN` Colab secret and saves results to Drive + optionally commits them (`save()`):
- `01_data_and_baselines` (CPU): rebuilds the data into `/content/rebuild` and compares it with the committed
  data (never overwrites it; Nov 27 local run: all 5 files identical), then reruns the rules + LR baselines.
- `02_qwen_validation` (GPU): zero-shot, few-shot, LoRA on pool val + normal_val, then `tune` for each.
- `03_test_scoring` (GPU, same GPU type as 02): Part A pool test + normal_test for the 3 Qwen methods and a
  comparison table (`results/comparison_pool_test.csv`); Part B behind `RUN_B`: retrains LR (deterministic, into
  `/content/lr`, checked against `results/lr_results.json`; `*.joblib` is gitignored), scores rules + LR
  (`score_baselines.py` → `results/baselines/`) and the 3 Qwen methods on test250 with
  `data/labels/test250_final.csv`, then all five again on the 60 check messages alone (`--subset
  annotation/check60_final.csv --tag check60`), and probes once labeled (Qwen only); tables
  `results/comparison_test250.csv`, `results/comparison_check60.csv`.
Guards in the scripts: scoring a test set needs `thresholds.json`; `tune` and LoRA `train` refuse once a test set
is scored in that folder; scoring refuses a GPU type different from the one recorded (`--allow-other-gpu`).
Labeling (app batches, sheets, agreement) stays on the laptop: it's file work around the chat apps.
- Few-shot (`qwen_prompt.py score --shots 8 --out results/fewshot`): 4 Yes + 4 No per signal from the frozen
  `data/fewshot/fewshot_examples.csv` (see below). Examples used are saved to `fewshot_examples.json`, reused.
- LoRA (`src/train_lora.py train|score --out results/lora`, then `qwen_prompt.py tune/evaluate`): r=16, α=32,
  dropout 0.05 on q/k/v/o, SEQ_CLS head on the last token (5 outputs), BCEWithLogitsLoss, AdamW 2e-4, 8 epochs
  (4 in the first Nov 30 run),
  batch 8, max 256 tokens, 6% warmup + linear decay. fp32 weights + autocast (bf16 on Ampere+, fp16 + loss
  scaling on T4). The kept epoch is the best macro AP on pool val. Adapter in `results/lora/adapter/`
  (~17 MB, committed so notebook 03 can load it). GPU runs are seeded but not bit-identical.
- Both tested end to end with Qwen2.5-0.5B on small subsets locally (head reload verified); not yet run on 1.5B.

Blind check 60: both sheets done (Avi Nov 29, Vatsal c880949). Avi's sheet was on `main` briefly (f30a2ad) before
Vatsal labeled, then hidden until he pushed. If he saw it, the report says so. Vatsal's first sheet (Nov 26) was
the pre-rebuild Nov 18 sheet (only 1 of its 60 messages in the current 60). It's kept unused in
`annotation/old/check60_vatsal_nov18build.csv`.
Human–human agreement (`annotation/check60_agreement.csv`): kappa URG 0.58, AUTH 0.49, INFO 0.34, GIFT 0.67,
TGTBT 0.53 (raw agreement 0.83–0.90); no probe-only positives from either person (kappa undefined). Positives
Avi/Vatsal: URG 20/12, AUTH 16/8, INFO 11/4, GIFT 14/8, TGTBT 6/11. 33 of 60 messages and 42 cells disagree.
Avi marks more on four signals, Vatsal more on TGTBT, which suggests systematic differences in reading the guide.
Settling them should add decision-log rulings.
Settle sheet (`annotation/check60_settle.csv`, from `llm_label.py settle`): one row per open cell (42 cells,
33 messages: URG 10, AUTH 10, INFO 9, TGTBT 7, GIFT 6), with columns avi, vatsal, final (1/0, decided together
from the guide) and ruling (the rule used, when the guide didn't settle it; it goes into the decision log).
`llm_label.py final` then writes `check60_final.csv` (agreed cells + settled cells); it refuses blank decisions.
Settled Nov 29 (9ec301b): all 42 decided, 24 to Avi's label and 18 to Vatsal's; the ruling column was left empty.
`annotation/check60_final.csv` built Nov 29 (checked: 438 agreed cells unchanged, 42 settled cells applied).
Positives: URG 16, AUTH 16, INFO 10, GIFT 11, TGTBT 12, probe-only 0; 35 of 60 messages have a signal.
Ruling added to `llm_guide.md`'s decision log (Nov 29): asking the reader to "update your account" is an
information request. It came from settling the 60, which are part of the 250, and the apps label the 250 with
it, so consensus accuracy on the 60 is somewhat optimistic; say so in the report. Decision-log rulings don't
change Qwen's prompts, which use only the core rule + definitions (checked: unchanged).

App batches for the 250 made Nov 29 (`data/llm_labels/test250`): 10 batches of 25 in test250 order, each with
the guide incl. the Nov 29 ruling (guide_sha 2b28ab6ab6a4). The short project_instructions.md differs from the
pilot's (which held the guide), so the apps' Project instructions must be replaced before labeling.
Apps labeled the 250 (Nov 29): all 20 replies parse cleanly (ChatGPT lines end in a stray `\` from copying;
it lands only in the free-text reason). Models: Claude Opus 5.5 (High effort) and GPT-6.2 Thinking (High).
The pilot used GPT-6 Thinking, so the ChatGPT version differs between pilot and 250; say so in the report. Claude marks more cells unsure (URG 15, AUTH 20, INFO 14) than ChatGPT (≤ 3 per signal).
Claude vs ChatGPT kappa: URG 0.99, AUTH 0.90, INFO 0.92, GIFT 0.99, TGTBT 1.00 (cells both decided).
consensus.csv: 62 of 250 messages have a blank cell; review.csv: 47 rows (the 190 minus check set).
Consensus vs `check60_final` (cells where consensus exists): agreement URG 0.93 (57 cells), AUTH 1.00 (53),
INFO 1.00 (57), GIFT 0.95 (58), TGTBT 0.90 (60; kappa 0.64, humans 12 positives vs consensus 8); none below
the 90% rule, TGTBT exactly at it. Optimistic for INFO, since the Nov 29 ruling came from the 60.

review.csv adjudicated (Nov 29, Avi): 62 open cells decided. Final 250 labels (`src/assemble_test_labels.py` →
`data/labels/test250_final.csv` + `_summary.json`): check60 rows from `check60_final`, review rows from `review.csv`,
the rest from consensus; `label_source` column says which. It checks review.csv covers exactly the open rows outside
the check set and changes no agreed cell. Sources: consensus 143, check60 60, review 47 (24.7% of the 190 app-labeled
messages needed a person). Positives: URG 71, AUTH 70, INFO 47, GIFT 59, TGTBT 29, AGE 1, SEC 0, PLAT 0 (all trained
signals ≥ 25, no top-up). Probe-only signals are effectively absent from the 250, so they are measured on the probes.
Per-signal kappa table: `results/label_agreement.csv` (`src/label_agreement.py`).
Scoring on labeled test sets: `src/score_baselines.py` (rules + LR, frozen) and `qwen_prompt.py evaluate` take
`--labels`, `--subset`/`--tag` (e.g. the 60 alone); both refuse to overwrite a result (`--force`). Tested on the
pool test split only (LR numbers equal `lr_results.json`). `train_lr.py` pickles `train_lr.Features`, so the
model loads anywhere `src` is on the path (the shim for pre-Nov 29 model files was removed Dec 5).

Few-shot examples, frozen Nov 30: `src/build_fewshot.py` (Vatsal) → `data/fewshot/fewshot_examples.csv` (signal, text,
label, origin; 4 Yes + 4 No per signal, 64 rows) + `fewshot_meta.json` (sha256, exact-overlap checks: 0 with test250,
pool val/test, normal sets, pilot, probes). Trained signals: pool train by keyword label (≤ 40 words, one per group,
2 of the No from phishing/spam). Probe-only signals: `data/fewshot/probe_examples.csv` (signal, text, label), Vatsal's
24 hand-written messages, each No assigned to the signal it was written as a near miss for. Changed by Claude (Nov 30)
without a human ruling: 4 No examples replaced because they were borderline or near-copied a test250 message ("over 18,
confirm account holder", prize-secrecy, Slack move, email disclaimer). `qwen_prompt.py --shots 8` reads only this file
(`--examples`), shuffled within signal (seed 8). 4 of the 40 trained examples are SMS-spam templates close to test250
messages (word Jaccard 0.6–0.86), as in the pool itself; a known limitation shared with LR/LoRA training.
Probe-only threshold policy (start 0.5, then the joint 2% cap) used as implemented.

50 probes written by Claude (Nov 30), not Vatsal: `data/probes/probes.csv` (msg_id probe01–50, text, source_label=probe,
age_probing, secrecy, platform_migration = intended labels, n_words, design = which group it was written for), shuffled
with seed 8. 27 messages carry a probe signal (7 per signal alone + 6 with two or three), giving positives AGE 11,
SEC 11, PLAT 12; 23 near misses (6 per signal + 5 scams with only trained signals). Checked: no exact or near copy (max
word Jaccard 0.38) of any message in messages.csv, the guide's quoted examples or the few-shot files. Only probe-only
signals are labeled (evaluate reports probe_signals only; baselines aren't scored on probes). No human label check
(decided Nov 30, for time); the report says the probes and their labels are synthetic, written by Claude.

Notebook 02 run on Colab (Nov 30, NVIDIA L4; zero-shot/few-shot fp16, LoRA bf16 autocast): commits 308b2db, dec90d1,
e33fa80. Colab's torchao 0.10 breaks recent peft (ImportError in LoRA); the install cell now uninstalls it.
Bug fixed (163a3e5): `tune` rounded thresholds to 5 decimals, which put a capped threshold back on the normal message's
score (zero-shot flagged 2.3% of normal_val, few-shot 2.1%); thresholds are now stored unrounded.
Validation against keyword labels (macro F1 at the frozen thresholds / best F1 without the precision floor / macro
AP): zero-shot 0.31 / 0.55 / 0.48, few-shot 0.41 / 0.58 / 0.48, LoRA 0.62 / 0.79 / 0.79 (4 epochs, AP still rising,
val loss up after epoch 2). The 2% cap was not the bottleneck; the precision ≥ 0.80 floor measured against keyword
labels was. Zero-shot's top keyword "false positives" include real signals the rules miss (personal-details request,
Apple ID "issues with your information", webmail expiry), but the 1.5B model also scores almost any spam high on every
signal. Zero-shot probe-only signals flag secrecy on 47 of 200 pool val messages.

Decided Nov 30 (before any test set was scored): relabel the 200 pool val messages in the apps and retune all
score-based methods on those labels; LoRA retrained for 8 epochs; record training and scoring times.
- `data/llm_labels/poolval`: `pool_val.csv` (the 200, shuffled seed 8), 8 batches of 25, same guide (sha 2b28ab6ab6a4)
  and project_instructions.md as the 250, model names prefilled from the 250 run (check they match).
- `--val-labels` in `train_lr.py` (C + thresholds), `qwen_prompt.py tune`, `train_lora.py train` (epoch choice).
  A blank consensus cell (disagreement or unsure) leaves that message out for that signal. Results record
  `val_labels` and `val_labeled_per_signal`. With keyword labels LR reproduces `lr_results.json` exactly (+ 2 keys).
- `train_lora.py train` deletes the folder's old val scores, thresholds and timing first (they belong to the old adapter).
- Timing: `train_lr.py` → `results/lr_timing.json` (kept out of lr_results.json so that stays reproducible);
  `train_lora.py` logs train vs val seconds per epoch + totals in `train_log.json`; every score run adds
  `<out>/timing.json` (seconds, ms per message, device; model load excluded). Notebook 03 Part A builds
  `results/method_cost.csv` (training time; ms per message on normal_test). LR timing is CPU, Qwen GPU; say so.
  Zero-/few-shot val timings from the first run were mostly lost (only few-shot normal_val: 1,221 s on the L4).
- Tested locally (fake labels, Qwen2.5-0.5B, 40 messages) before the real labels existed.
Pool val app labels done (Nov 30, same models as the 250): all 16 replies parse cleanly; Claude vs ChatGPT kappa
URG 0.94, AUTH 1.00, INFO 0.94, GIFT 0.98, TGTBT 0.93; 45 of 200 messages have a blank cell (mostly Claude unsure:
URG 15, AUTH 16, INFO 8). Labeled cells / positives: URG 181/43, AUTH 184/42, INFO 189/31, GIFT 194/23, TGTBT 197/7
(only 7 TGTBT positives: its threshold is noisy). Keyword labels on the same cells give far fewer positives (URG 19,
AUTH 29, INFO 17, GIFT 14, TGTBT 9; agreement 0.83–0.98), so the rules miss many signals the guide counts.
Ranking quality (macro AP) is higher against the app labels for every method: zero-shot 0.48→0.56, few-shot
0.48→0.68, LoRA (old 4-epoch adapter) 0.79→0.87.
Retuned locally on the app labels (deterministic; notebook 02's tune cells give the same files):
- LR (`results/lr_results.json`, `lr_timing.json`): C 16→1, thresholds lower (0.29–0.47, TGTBT 0.93); normal_test
  false alarms 0.1%→1.0%; on the keyword-labeled pool test split macro P/R/F1 0.85/0.59/0.66 → 0.67/0.79/0.66.
- zero-shot: val macro F1 0.33 (AUTH and INFO recall ≤ 0.03, TGTBT precision rule not met); few-shot: 0.58 (AUTH
  and INFO precision rule not met). The 2% cap is still not the binding constraint; the precision floor is.
- LoRA: notebook 02 rerun on Colab (Nov 30, L4, commits a37d991–bb74325; zero-/few-shot thresholds identical to the
  local tune apart from the path separator). 8 epochs, 44.7–45.8 s training each (358.8 s total, + 1.6 s val pass);
  kept epoch 1 (val macro AP 0.857 on the app labels; epochs 2–8: 0.820–0.845). Val loss is lowest at epoch 1 and rises
  every epoch (0.24 → 0.60) while train loss falls to 0.0001: after one epoch the model fits the keyword labels,
  which the app labels disagree with. The pick is nearly a tie: without TGTBT (7 positives, AP 0.73–0.88 across
  epochs) epochs 1 and 8 score 0.850 vs 0.852. Report it as is (the rule is best macro AP on val).
  Thresholds 0.06–0.49, precision rule met for all 5, normal_val flagged 0.4%. Scoring 4.8 ms/message (normal_val, L4).
Validation P/R/F1 on the app labels at the frozen thresholds (in-sample): macro F1 zero-shot 0.33, few-shot 0.58,
LoRA 0.74; normal_val flagged 2.0%, 2.0%, 0.4%.

Data description for the report and slides (Nov 30): `src/data_report.py` → `report/data/` (6 figures, `tables.md`,
`examples.md`, and `data_section.md`, a draft Data section + 3-slide plan). Examples are hand-picked by msg_id from pool
train/val (not the test sets). Notable facts it surfaced: the normal sets have no legit email (the 2% cap says nothing
about work email); 56 of 205 phishing/spam test messages have no trained signal (28 phishing footers/subject lines,
28 spam ads); 84 of 149 test messages with a signal show 2+; rules vs apps on pool val: 66 cells missed, 8 over-fired.
matplotlib added to requirements.txt.

Notebook 03 run on Colab (L4), Part A (394f519–6c25ad8) and Part B (58bf12e–e4939e4). All test sets are now used:
no more tuning, retraining or rescoring. Part B first failed its LR equality check only because lr_results.json held a
Windows path; paths are now stored with forward slashes (443cea9), numbers were identical.
Test250 (final labels), macro P / R / F1 at the frozen thresholds, then macro AP (`results/comparison_test250.csv`):
rules 0.88 / 0.48 / 0.61 (no scores, so no AP); LR 0.83 / 0.63 / 0.71, AP 0.83; zero-shot 0.56 / 0.22 / 0.26, AP 0.53;
few-shot 0.69 / 0.51 / 0.47, AP 0.64; LoRA 0.83 / 0.51 / 0.62, AP 0.80.
Per-signal F1 (URG/AUTH/INFO/GIFT/TGTBT): rules .71/.57/.60/.47/.72; LR .71/.77/.72/.77/.59; zero-shot
.37/.00/.04/.55/.36; few-shot .16/.55/.61/.70/.32; LoRA .44/.64/.71/.72/.60.
Check60 alone (`comparison_check60.csv`), macro F1: rules 0.65, LR 0.77, zero-shot 0.27, few-shot 0.44, LoRA 0.67; same
ranking, so the app-made labels don't favor the Qwen methods.
Findings: LR is the best method on the 250, LoRA second (close on precision, lower recall, mostly URG recall 0.30).
The precision floor kept every high-precision method's recall low; the rules are precise (0.79–0.94) but miss about half.
Zero-shot thresholds sit at 0.998–0.999 (the model says Yes to almost everything), which kills AUTH and INFO.
Few-shot flips URG (recall 0.09) and AUTH (precision 0.41). Probe-only signals on the 250 (which has none): few-shot
flags SEC 57 and PLAT 78 of 250, zero-shot SEC 82, PLAT 52, AGE 24, so they over-fire on real scams.
Probes (50, synthetic), F1 AGE / SEC / PLAT: zero-shot 0.83 / 0.63 / 0.61, few-shot 0.95 / 0.74 / 0.67 (AP 0.99 / 0.81 /
0.88); few-shot helps on every probe signal.
False alarms on normal_test (Part A): rules 0.3%, LR 1.0%, zero-shot 2.0%, few-shot 2.1% (just over the cap), LoRA 0.2%.
Cost (L4, ms per message on test250): zero-shot 137, few-shot 1,225, LoRA 9.0; LR 0.2 on CPU. Training: LR 0.9 s
(CPU), LoRA 358.8 s (8 epochs; kept epoch 1 after 45.8 s).
Bootstrap intervals (Nov 30, `src/bootstrap_ci.py` → `results/bootstrap/`): reads the saved scores and frozen thresholds,
rebuilds rules/LR predictions locally (checked equal to the committed tables), resamples groups (group_id) 5,000 times,
seed 8, 95% percentile intervals; the same resamples for every method, so differences are paired. Test250 macro F1:
rules 0.61 [0.55, 0.67], LR 0.71 [0.65, 0.77], zero-shot 0.26 [0.21, 0.31], few-shot 0.47 [0.41, 0.53], LoRA 0.62
[0.55, 0.68]. Paired differences: LR − LoRA macro F1 +0.09 [0.04, 0.14] (AP +0.03 [0.00, 0.07]); LoRA − rules +0.01
[−0.05, 0.07] (a tie); LoRA − few-shot +0.15 [0.08, 0.22]; few-shot − zero-shot +0.21 [0.14, 0.27]. Per-signal F1
intervals are wide (TGTBT about ±0.17). Probes: zero-shot vs few-shot intervals overlap on every signal (50 messages),
so "few-shot helps on probes" is suggestive only. normal_test false alarms: zero-shot 2.0% [1.2, 2.9], few-shot 2.1%
[1.3, 3.0] (about half the resamples above 2%), LR 1.0% [0.4, 1.6], rules 0.3%, LoRA 0.2%.

Results figures (Nov 30, `src/results_report.py` → `report/results/`, read-only from committed results): figR1 LoRA
train vs val loss + val AP per epoch, figR2 LR train vs val log loss per signal + C search (the "training and validation
errors" graphs the report asks for; train loss is vs keyword labels, val vs app labels, said in the captions), figR3
test250 macro F1/AP with intervals, figR4 per-signal F1, figR5 PR curves with the frozen operating points, figR6 false
alarms, figR7 quality vs cost, figR8 probes; `tables.md` has the numbers.

Cohort-report deck (Nov 30, for Dec 2; local only, report/slides/ is gitignored, not on GitHub): `report/slides/Team8_cohort_report.pptx` (16 slides, no appendix, made for upload to Google Slides), built by
`report/slides/build_deck.js` (pptxgenjs) from slide versions of the figures (`report/slides/make_slide_figs.py` →
`report/slides/figs/`, no figure titles/footnotes; slide 9 is a slide-only LoRA + LR training-vs-validation figure).
The talk script (~12 min) is in each slide's speaker notes and in `report/slides/Team8_cohort_report_script.md`;
presenters Avi 1–3, 6–7, 9–11; Vatsal 4–5, 8, 12–15; both 16.

Code review (Dec 5, no result changed): removed dead code (`--pool`/`--pool-out`, the pickle shims, an unused `Xte`
and unused parameters), shared the source sampler (`build_splits.sample_by_source`) and the 2% cap
(`train_lr.apply_false_alarm_cap`, used by `qwen_prompt.py tune`), constants imported instead of redefined,
`train_lora.py --epochs` default 8, usage lines use forward slashes, eval files store `--subset` with forward slashes
(Windows runs wrote backslashes). `ruff check src --select E,W,F --line-length 120` is clean apart from the frozen
regexes in keyword_rules.py and the app-instruction text in llm_label.py. Checked by rerunning every CPU step into a
scratch folder: data, splits, LR, thresholds (retuned from saved scores), every eval file, labels, few-shot file,
bootstrap tables, and the report/slide figures are byte-identical to the committed ones.
Independent correctness audit (Dec 5, separate code written from this file, not the project's functions): data
invariants and leakage (no group in two sets; no email/URL/inbox-name leaks; pool labels = rules v2), the label chain
(reply parsing, consensus, settling, final 250, every kappa), an LR retrained from the spec (same C and thresholds), the
threshold policy re-implemented (same thresholds for all three Qwen methods), every P/R/F1/AP/false-alarm number and
comparison table, a separate bootstrap (intervals within ±0.004), and the few-shot examples used. 91+ checks, no code
bug found. Two caveats for the report: 2 of the 250 test messages are near-copies of SMS-spam templates in the pilot
(word Jaccard 0.54 and 0.69; the pilot was used to refine the rules and guide), and one email chunk has 63 words after
cleaning (masking can lengthen a chunk cut at 60).

Next: report and final talk (Dec 9 talk, Dec 13 report).

Round 2 (decided Dec 8, after all round-1 test sets were scored). Goal: test the cohort report's claim that the
keyword training labels, not the model, limit the results. Round-1 results stay the primary results. Round-2 numbers
on the 250 are reported as "test set already seen"; the clean round-2 comparison is test2 (URG/AUTH/INFO only).
Planned, all decided on validation and written to `results/round2/` (the round-1 folders and guards stay untouched):
LR and LoRA-1.5B retrained on app labels (blank cells masked; keyword vs app labels is the ablation), threshold policy
and LR's C by grouped cross-validation over the app-labeled pool, few-shot examples rebuilt from app-labeled train
(human-checked), a 7B arm (QLoRA + zero-shot) for labels vs model size, an LR + LoRA score average, probe-only hard
negatives, error analysis, LR top words, a blind human check of the 50 probes. Dropped Dec 8: NLI zero-shot (the report
only needs the Yin, Hay & Roth 2019 summary, not results). Decided Dec 8: thresholds, C and epoch by cross-fitting over
pool train + val (1,799 messages), not on the 200 val alone.
Why the labels: on pool val, 20 of the 29 app-labeled urgency positives LoRA misses have keyword label 0 (threats
without trigger words), and the frozen few-shot set has keyword-label errors (AUTH No "We Blocked This Transaction").
Labeling runs built Dec 8 (same guide sha 2b28ab6ab6a4, project_instructions.md and models as the 250 and poolval):
- `data/llm_labels/test2`: 9 batches of 25 (the 250's batch size). Label and adjudicate review.csv before any
  round-2 method is scored on test2; never use it for a round-2 choice. No blind human check (the 60 validated the
  process with the same guide and models).
  Labeled Dec 8 (same models; ChatGPT replied to some batches as markdown tables, which parse the same): all 18
  replies clean, Claude vs ChatGPT kappa URG 0.99, AUTH 0.98, INFO 1.00, GIFT 1.00; 63 of 222 messages had an open
  cell (77 cells, 74 of them Claude unsure), all decided in review.csv. Who decided (`review_decisions.csv`, reasons per
  cell): Claude Code (Claude Opus 5.5) 55 cells, Avi 22 (checking Claude Code's proposal), not a person alone as the
  labeling plan says; the report must say so. Final positives (consensus + review): URG 73,
  AUTH 100, INFO 49, GIFT 10, TGTBT 0, probe-only 0.
- `data/llm_labels/pooltrain` (`src/pooltrain_labels.py input`): the 1,200 phishing/spam/legit messages of pool train
  (642/358/200; chat and ham keep keyword labels) + the 25 messages of poolval batch_01, shuffled seed 8, in 13
  batches of 100 (last 25) to save hand work. `pooltrain_labels.py check` compares each app's labels on those 25
  with its own batch-of-25 labels (`batchsize_check.csv`); they are dropped from the training labels. Only about 5
  positives per signal among the 25, so the check catches gross drift only.
  Labeled Dec 8 (same models): all 26 replies parse cleanly (1,225/1,225 per app). Batch-size check passed: on the 25,
  each app's batch-of-100 labels match its batch-of-25 labels on 96–100% of cells both decided (Claude 100% on every
  signal; ChatGPT 24/25 on URG and GIFT). Claude vs ChatGPT kappa URG 0.92, AUTH 0.88, INFO 0.98, GIFT 0.98, TGTBT
  0.96. On the 1,200 (check set dropped), labeled cells / app positives / keyword positives on those cells: URG
  1,111/334/169, AUTH 1,066/279/204, INFO 1,104/210/128, GIFT 1,169/197/106, TGTBT 1,177/71/84. The apps find
  1.4–2.0× the rules' positives on four signals (URG 2.0, AUTH 1.4, INFO 1.6, GIFT 1.9; app-only positives URG 171, AUTH 109, INFO 85, GIFT 101) and the rules
  rarely fire where the apps say no (keyword-only URG 6, AUTH 34, INFO 3, GIFT 10, TGTBT 23). Blank cells (89–134 per
  signal, 312 messages, almost all phishing/spam) are left out of training for that signal, as for pool val; review.csv
  (319 rows incl. the check set) is not filled. Probe-only consensus positives: AGE 3, SEC 1, PLAT 1.

Round-2 code built Dec 8 (tested locally with Qwen2.5-0.5B on 12–40-message subsets, the report on fake labels and
scores; nothing scored on test2 yet; not yet run on Colab):
- `src/round2_labels.py` → `data/round2/`: `train_labels_app.csv` (pooltrain consensus for the 1,200 minus the 25 check
  messages, poolval consensus for the 200, keyword labels for the 399 train chat/ham with 1 keyword positive; blanks
  kept), `train_labels_keyword.csv` (pool.csv labels), `folds.csv` (5 folds by group_id, stratified by source, seed 8;
  359–360 messages each), `summary.json`. The app labels tune every round-2 method, in both arms. App vs keyword cells
  differ on URG 207, AUTH 160, INFO 102, GIFT 120, TGTBT 37 messages; app positives URG 377, AUTH 321, INFO 242,
  GIFT 221, TGTBT 78 (keyword 199/263/166/130/100).
- `assemble_test_labels.py --set test2` → `data/labels/test2_final.csv` (+ `_summary.json`; consensus 159, review 63;
  the 250's rebuild is byte-identical).
- `src/round2_lr.py`: per fold, TF-IDF + LR fitted on the other 4 folds (a blank cell leaves that message out for that
  signal); C by out-of-fold mean AP; refit on all 1,799 (`lr_model.joblib`, gitignored, deterministic). The C grid is
  round 1's widened to 0.0625–64 because round 1's ends were picked (local run: keyword C 0.25, app C 16). `score-r1`
  scores round 1's frozen LR on new sets (`results/round2/r1_lr`).
- `train_lora.py` new options, round-1 behavior unchanged: `--train-labels` (masked BCE: blank cells add no loss and no
  gradient; equals BCEWithLogitsLoss without blanks; checked), `--folds/--fold` (held-out scores after every epoch,
  no adapter), `--train-set trainval --stop-after E` (refit with the same schedule, stop at the chosen epoch),
  `--load-4bit` (QLoRA, NF4 + double quant, head kept full precision via llm_int8_skip_modules; trained head reloads
  exactly, checked) and `--grad-checkpointing`. `score` reads the model and 4-bit setting from train_log.json.
- `src/round2_tune.py`: `pick-epoch` (best out-of-fold macro AP, ties to the earlier epoch); `tune`: floor 0.80 / 0.70 /
  none chosen by the pooled held-out macro F1 over the 5 folds (thresholds set on 4 folds + the 2% cap, applied to the
  5th; ties to the higher floor), then thresholds on all 1,799 + the cap on normal_val (scored by the refit model).
  Its vectorized threshold search equals train_lr.best_threshold (3,000 random cases) and reproduces round 1's three
  thresholds.json. Few-shot examples are left out of tuning for their own signal (`--exclude-examples`). `average`
  makes the LR + LoRA score mean. Refuses once a test set is scored in the folder.
- `src/build_fewshot_r2.py`: `build` → `data/fewshot_r2/check_sheet.csv`, 111 ranked candidates from pool train (≤ 40
  words, one per group): per trained signal 7 Yes (need 4), 4 scam near misses (other signal 1, need 2), 4 ordinary No
  (legit/ham/chat, need 2); per probe signal Vatsal's 4 Yes, his 4 near misses (need 2) and 4 real-scam hard negatives
  (need 2). A person types ok = 1/0 for every row; `freeze --checked-by` takes the first ok rows per slot →
  `fewshot_examples.csv` + `fewshot_meta.json` (overlap checks with every evaluation set).
  Checked and frozen Dec 8 by Claude Code (Claude Opus 5.5), not a person (Avi asked for it): three passes against
  llm_guide.md (definitions; core rule + decision log; app/keyword labels and repeats). 11 of 111 candidates rejected
  (reasons in the sheet's note column): adult content or a lone "call now" (2 urgency, 1 TGTBT near miss), a weak
  "Admin." authority claim, 3 unclear gift offers, 2 repeats of the "URGENT! ... prize GUARANTEED" template, a Spanish
  message, and one with the Nazario inbox name. Every kept label agrees with the app consensus. Say in the report
  that the round-2 examples were checked by Claude, not by a person.
- Cleaning miss found Dec 8 (data frozen, not fixed): 7 phishing messages of 92,691 keep the inbox name glued to the
  next word ("joseTo", "joseYour"); 1 is in the pool, none in test250 or test2. A known limitation for the report.
- `qwen_prompt.py`: set `trainval`; test2 and normal_test2 count as test sets for the guards.
- `src/round2_report.py` → `results/round2/report/*.csv` + `report/round2/` (figures, tables.md): test2 (macro over
  URG/AUTH/INFO) + normal_test2, test250 (seen), probes + probe-only firing on real scams, paired group bootstrap
  (B 5,000, seed 8; vectorized weighted AP equals sklearn), validation and cost tables. `--validation-only` reads no
  test set. `src/round2_analysis.py`: out-of-fold errors with the keyword label next to each, LR top word n-grams.
- `notebooks/04_round2.ipynb` (L4; resumable, every step skips saved work): Part A tunes LR (both arms), LoRA 1.5B
  (both arms, ≤ 4 epochs), zero-shot 1.5B and 7B, few-shot 1.5B (needs the frozen round-2 examples), the average,
  QLoRA 7B (both arms, ≤ 3 epochs, saved per fold); Part B (RUN_B) scores test2, normal_test2, test250 and the probes,
  round 1's frozen methods on test2/normal_test2, then the report and analyses.
- Local LR run (scratch, the notebook recomputes it): cross-fitted macro F1 against app labels 0.78 trained on keyword
  labels vs 0.85 on app labels (validation, not test).
- Blind probe sheets: `annotation/probes_blind_{avi,vatsal}.csv` (50 probes shuffled, all 8 signals at 0), still blank;
  each person fills theirs alone, then `llm_label.py agreement` against `data/probes/probes.csv` and each other.
  Probe check Dec 8 by Claude Code (Claude Opus 5.5), at Avi's request: `annotation/probes_check_claude.csv`, labeled
  from the text alone in three passes before opening the intended labels; agreement with `probes.csv` 50/50 on AGE
  (11), SEC (11) and PLAT (12), kappa 1.00. Not independent: the probes were written by Claude, so this is a
  consistency check, not a human validation; the report must say so. Trained-signal labels and two unsure cells
  (URG probe17, INFO probe44) are in the file but used nowhere.
- `.gitignore`: `results/**/*.joblib` (every `*.joblib` since Dec 11); `requirements-llm.txt`: bitsandbytes.

Notebook 04 Part A run on Colab (Dec 8–9, L4; commits 60e5bca–bd90601), all 10 methods. Checked locally Dec 9: every
thresholds.json and the average rebuild identically from the saved scores; held-out ids = fold ids; the few-shot run used
the 64 frozen examples. Cross-fitted macro F1 against app labels (keyword → app training labels): LR 0.78 → 0.85 (C 0.25
/ 16), LoRA 1.5B 0.76 → 0.88 (epoch 3 / 4), QLoRA 7B 0.75 → 0.87 (epoch 3 / 3); LR + LoRA average 0.89; zero-shot 1.5B
0.48, few-shot 1.5B 0.62. Floor chosen: none for zero-shot 1.5B, few-shot 1.5B and 7B keyword (precision rule not
applied there). The chosen epoch is the last allowed for LoRA 1.5B app and both 7B arms (AP still rising slightly; limits
were fixed in advance, report as is). normal_val flagged: trained 0.2–0.8% (LR app 1.8%), prompted at the 2% cap.
Fold training: LoRA 1.5B ~13 min per arm (+ 2.5–3.5 min refit), QLoRA 7B ~60 min per arm (+ 15 min refit).
Zero-shot 7B rescored as log-odds (decided Dec 9, before any test set was scored): the first run's probabilities
(5 decimals) tied at 0 and 1 (urgency 228 at exactly 1.0, 1,989 at 0; TGTBT threshold 1.0, precision 0.52); CV macro F1
was 0.75. `qwen_prompt.py score --log-odds` stores log P(Yes) − log P(No), with the Yes/No logits computed in fp32 from
those output rows only (fp16 logits step by ~0.02); the probability path is unchanged (round-1 thresholds reproduce).
The scale is kept in prompt_meta.json (`score_scale`), later runs in the folder reuse it, mixing is refused, and
probe-only thresholds start at 0 instead of 0.5. Tuning on log-odds equals tuning on probabilities (checked on
zeroshot15). Notebook 04 cell A3 removes the old zeroshot7 files and rescores (~26 min); the probability run stays in
git history (e7ca77d).
Rescored on Colab Dec 9 (9f92392): no ties left (≤ 3 equal scores per signal), score range −28.5 to 24.0; CV macro F1
0.75 → 0.76 (floor none), trainval macro AP 0.76 → 0.84.

Notebook 04 Part B run Dec 9 (7001530, f02642a): every test set of round 2 is now used; no more tuning or rescoring.
Checked locally: Part B changed no thresholds, train/val scores or adapters (round-1 folders only gained test2 score
files, timing entries and `score_scale: probability` in prompt_meta.json); `round2_report.py` rerun gives identical
CSVs (figures differ only in rendering, local matplotlib); test2 F1/AP/false alarms recomputed independently for 5
methods match; round-1 zero-shot and zeroshot15 test2 scores are identical (same model and prompt).
test2 (unseen; macro over URG/AUTH/INFO), macro F1 [95% CI] / AP: rules 0.64 / –; LR r1 0.75 / 0.87; LR keyword 0.75 /
0.86; LR app 0.82 [0.77, 0.86] / 0.90; zero-shot 1.5B r1 0.18 / 0.80; zero-shot 1.5B r2 0.61 / 0.80; zero-shot 7B 0.77
/ 0.89; few-shot r1 0.51 / 0.83; few-shot r2 0.76 / 0.83; LoRA r1 0.59 / 0.83; LoRA 1.5B keyword 0.75 / 0.86; LoRA 1.5B
app 0.85 [0.81, 0.89] / 0.94; QLoRA 7B keyword 0.72 / 0.85; QLoRA 7B app 0.86 [0.81, 0.89] / 0.94; LR + LoRA average
0.84 / 0.93. Paired differences (macro F1): app − keyword labels LR +0.07 [0.03, 0.11], LoRA 1.5B +0.10 [0.05, 0.16],
7B +0.14 [0.09, 0.19]; 7B − 1.5B with app labels +0.005 [−0.03, 0.04] (a tie); zero-shot 7B − 1.5B +0.17 [0.11, 0.24];
LoRA 1.5B app − round-1 LoRA +0.26 [0.20, 0.33]; LR app − LoRA 1.5B app −0.03 [−0.07, 0.00]. Setup gain (Dec 9, for the deck; same code and resamples as round2_report.evaluate with two pairs
added, not in pairs_test2.csv; the 28 existing pairs reproduce exactly): LoRA 1.5B keyword − round-1 LoRA macro F1
+0.16 [0.10, 0.21], AP +0.03 [−0.01, 0.07] (mostly a better operating point); LR keyword − round-1 LR F1 +0.01
[−0.03, 0.04]. So LoRA's 0.59 → 0.85 = +0.16 setup (more data, cross-fitted epoch/floor/thresholds) + 0.10 labels. Round-2 zero-/few-shot
gain over round 1 is thresholds only for zero-shot (same scores, AP equal) and mostly thresholds for few-shot (AP
+0.004). GIFT on test2 has 10 positives (per-signal only, very wide intervals).
normal_test2 false alarms: LoRA 1.5B app 0.2%, average 0.2%, 7B app 0.3%, LR app 1.3%, zero-shot 7B 2.2% [1.3, 3.2] and
few-shot r2 2.1% [1.3, 3.0] (over the cap; ~60% / 53% of resamples above 2%), round-1 LoRA 0.0%.
test250 (seen) macro F1 over 5 signals: LR app 0.80, LoRA 1.5B app 0.83, 7B app 0.83, average 0.84 (round 1: LR 0.71,
LoRA 0.62); same pattern as test2.
Probes F1 AGE / SEC / PLAT: zero-shot 7B 0.95 / 0.88 / 0.96 (AP 1.00 / 0.98 / 1.00) and it fires on almost no real
scams (test2: 0 / 2 / 4 of 222; test250: 1 / 0 / 1 of 250), unlike the 1.5B prompts (SEC 39–60, PLAT 38–57 on test2).
Few-shot r2 PLAT fell to 0.38 (flags 4 of 12; the scam hard negatives made it cautious). 50 synthetic probes: wide CIs.
Cost (L4, ms per message on normal_test2): LoRA 1.5B 4.7, QLoRA 7B 13.8 (keyword arm 13.6), zero-shot 1.5B 118, zero-shot 7B 497, few-shot
1,203; LR 0.1 (CPU). Cross-fitting training: LoRA 1.5B ~806 s per arm, 7B ~3,574 s per arm.

Final check (Dec 9, before the talk; no result changed). (1) End-to-end rerun of every CPU step in a fresh clone (data,
splits, test250, test2, LR, label parse/merge/assembly, few-shot files, round-2 labels and folds, baselines, round-1
retune, bootstrap, round-2 LR fit + scoring, every round-2 tune, pick-epoch, average, reports): all data, labels, scores
and thresholds reproduce. Differences only in timing files, figure rendering, the `score_scale` key (added to
thresholds.json after most round-2 tunes ran), r1_lr thresholds in the 15th digit (round-1 LR retrained on Colab), and a
backslash path in data/fewshot/fewshot_meta.json (now a forward slash). (2) Code review of 3c41c7d..HEAD; fixed:
`round2_tune.py average` refuses log-odds inputs, `train_lora.py --stop-after` must be 1..--epochs, the clipboard helper
checks its memory handle, a misnamed matrix in round2_lr.py and a log line in round2_analysis.py. Left as known: LoRA
scores are stored with 5 decimals, so many tie at 0 and 1 (test2 macro AP moves at most 0.0015 across tie orders; F1
unchanged), and bootstrap AP is implemented twice (bootstrap_ci.py, round2_report.py; equal to 3e-16). (3) Independent
recomputation: every test2 macro F1 / AP and normal_test2 false-alarm rate of the 15 methods (sklearn), thresholds of 3
round-2 methods by a plain loop, test2 / normal_test2 groups disjoint from every other set, and a separate paired group
bootstrap (intervals within ±0.003).

Final-talk deck (Dec 9; local only, report/slides/ is gitignored): `report/slides/Team8_final.pptx`, 7 slides for 10
minutes, built by `report/slides/build_final_deck.js` (same theme as the cohort deck) from
`report/slides/make_final_figs.py` (figF_data from the split and label files; figF_labels_test2 and figF_probes from
results/round2/report) and round 1's figR3_test250_macro. Slide 2 shows the data distribution and example messages
(the professor asked for this at the interim talk): source mix per set, signal frequency in training / Test 250 /
Test 2, and five pool train/val examples with their labels. Script in the speaker notes and
`report/slides/Team8_final_script.md` (1,386 words); Avi 1, 3, 6 and half of 7, Vatsal 2, 4, 5 and half of 7.

Code simplified (Dec 11, branch `simplify`): 23 scripts → 12 files in the layout above. Checked by rerunning every CPU step
(scratch copy): messages.csv and every set identical (pool.csv only gains `fold`, equal to the old folds.csv); every
label file byte-identical (consensus, check60_final, test250/test2 final; pool_app equals train_labels_app); kappa
tables equal; both few-shot files identical; batch files and project instructions identical; LR scores and thresholds
identical in both rounds (round 1 differs by ≤ 5e-5, the old 4-decimal rounding). The GPU outputs were moved into the
new layout (no GPU rerun) and every threshold of the 10 GPU methods and the average retuned with `tune.py` equals the
committed one exactly. Rebuilt tables: every round-2 interval and pair identical to round2_report's, round 1's within
the old 3-decimal rounding. GPU code smoke-tested locally (RTX 2060, Qwen2.5-0.5B standing in for every Qwen model, 6–16 messages per set): zero-shot (probability and log-odds), few-shot, round-1 LoRA, round-2 LoRA (5 folds + refit), QLoRA 4-bit, test scoring; a reloaded adapter reproduces its training-time scores exactly; a fresh run picks the committed few-shot example order. New LoRA runs store
scores with 8 decimals (old: 5, which tied at 0 and 1).
Colab check (Dec 11): the first Colab run of `experiment.py data` refused to overwrite pool.csv. Colab's older
scikit-learn draws a different pool split: StratifiedGroupKFold shuffles differently before 1.8 (bisected locally:
1.6.1 and 1.7.2 change `split` in 688 rows and `fold` in 1,695; 1.8.0 and 1.9.1 reproduce it; pandas 2.2 vs 3.1 makes
no difference; the test and normal sets never differ). requirements.txt now needs scikit-learn >= 1.8; messages.csv is
guarded like the sets; the refusal names the changed columns and the scikit-learn version.
On Colab the data stage then reproduced every data and label file; only the two fewshot_meta.json differed, because
their SHA-256 was taken over the Windows (CRLF) checkout. Hashes now ignore line endings (same on Windows and Linux).
First full Colab run (Dec 11) trained nothing: reopening the notebook from GitHub reset `RESULTS` to the committed
`results`, so every step found its output and skipped (only the LR stage of an earlier attempt reached `runs/rerun1`).
It also showed that `results/tables/lr_top_words.csv` came out empty on a fresh clone (the LR models are gitignored)
and that `runs/rerun1` models were committed (the ignore rule covered only `results/`). Fixed: the notebook defaults to
`RESULTS = "runs/rerun1"` and says in the config cell whether it trains; `lr.load_model` refits a missing final model
from the C in lr_log.json (scores equal the committed ones exactly); every `*.joblib` is ignored.
Full rerun on Colab (Dec 11–12, L4, `runs/rerun1`, commits 2b8dd4a–7fed643): all 15 methods trained, tuned and scored;
the test commit touched only test score, timing and prompt_meta files (thresholds frozen first). Checked locally Dec 12:
rules, all LR and every prompted method (zero-/few-shot 1.5B both rounds, zero-shot 7B) reproduce exactly (identical
test2 scores, identical tables); QLoRA 7B both arms nearly so (same epochs, scores within 1e-5, same metrics to 0.003).
LoRA 1.5B moves: round-2 arms keep their epochs (keyword 3, app 4); test2 macro F1 keyword 0.749 → 0.768, app 0.852 →
0.837, average 0.839 → 0.856. Round-1 LoRA's epoch pick flipped from 1 to 3 (val macro AP 0.8562 vs 0.8570, a near tie
in both runs): test250 0.620 → 0.645, test2 0.592 → 0.748, normal_test false alarms 0.2% → 0.9%. So the Dec 9 "setup
gain" (LoRA keyword − round-1 LoRA +0.16) shrinks to +0.02 [−0.02, 0.06] and LoRA app − round-1 LoRA from +0.26 to +0.09;
round-1 LR − LoRA on test2 goes from +0.15 to −0.003 (a tie). Label gains hold: app − keyword LR +0.07, LoRA 1.5B +0.07
[0.02, 0.12] (was +0.10), 7B +0.14. 7B − 1.5B (app) +0.02 [−0.01, 0.05], still a tie. Round-1 LoRA's result depends on a
near-tied epoch choice; say so in the report.
Fixed Dec 12: fig3's x-axis label was cut off (now two lines), and `figures.main` kept the previous call's output
folder (a second call in one process wrote into the wrong figures folder); both figure sets rebuilt.
Second full rerun on Colab (Dec 12, L4, `runs/rerun2`, commits 8cc4c47–f45fe78), checked the same way: complete, the
test commit touched only test score/timing/prompt_meta files. Rules, LR and every prompted method identical to Dec 9;
QLoRA 7B identical to 3 decimals in all three runs. Round-1 LoRA picked epoch 1 again (val AP 0.855; epoch 3 0.836 this
time): test2 0.611, test250 0.613, close to Dec 9 (0.592 / 0.620), so rerun1's 0.748 was the epoch flip. Test2 macro F1
across the three runs (Dec 9 / rerun1 / rerun2): round-1 LoRA 0.59 / 0.75 / 0.61; LoRA 1.5B keyword 0.75 / 0.77 / 0.75,
app 0.85 / 0.84 / 0.84; average 0.84 / 0.86 / 0.84. Paired, rerun2: LoRA app − keyword +0.09 [0.04, 0.15]; 7B − 1.5B
(app) +0.01 [−0.02, 0.05]; round-1 LR − LoRA +0.13 [0.08, 0.20]; setup gain (LoRA keyword − round-1 LoRA) +0.14.
So the Dec 9 conclusions hold in 2 of 3 runs; only rerun1's epoch flip broke the round-1 LR vs LoRA comparison.
Decided Dec 12 (Avi): the second rerun is the reported run. `runs/rerun2` became `results/` and its figures
`report/figures/` (rerun1 deleted; the Dec 9 results stay in git history, last at 1e37c27; the two label-agreement tables
in results/tables come from `labels.py build` and were kept). The report quotes these numbers; where they differ from the
Dec 9 talk it is LoRA 1.5B only (test2 macro F1: round-1 LoRA 0.59 → 0.61, keyword arm 0.75, app arm 0.85 → 0.84,
average 0.84). Checked locally: `validate --cpu`, `test --cpu` and `report` on the new results/ reproduce every run file
and table (figures differ only in rendering). `lr_top_words` now breaks coefficient ties by n-gram (Windows and Colab
ordered one tie differently). The notebook's default fresh folder is `runs/rerun`. The Status history above (Nov 30 –
Dec 9 numbers) describes the earlier runs.

Known limitations for the report: phishing emails date 2015–2022 but legit emails 1992–2008 (era
vocabulary confound); keyword labels encode the rules' bias; small test sets; DailyDialog is scripted.

## Commands (Windows PowerShell, from the project folder)
```powershell
python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt   # + requirements-llm.txt for Qwen
Expand-Archive data\raw\nazario5_trec07.zip data\raw\naz; Expand-Archive data\raw\smsspamcollection.zip data\raw\sms; Expand-Archive data\raw\dailydialog.zip data\raw\dd
python src\experiment.py list                  # methods and what is done
python src\experiment.py data                  # clean, sets, labels, few-shot files (CPU; must reproduce the committed files)
python src\experiment.py validate --cpu        # rules + LR; without --cpu every method (GPU: use Colab, notebooks\pipeline.ipynb)
python src\experiment.py test --cpu            # test sets, once, with the frozen thresholds
python src\experiment.py report                # results\tables + report\figures
python src\experiment.py validate r1_lora --results runs\smoke --limit 16 --model Qwen/Qwen2.5-0.5B-Instruct   # GPU smoke test
# App labeling (a new run): batches -> paste into each app's Project (one new chat per batch), save replies as
# <run>\replies\<app>\batch_NN.txt -> build (stops and lists batches to redo) -> a person fills review.csv -> build
python src\labels.py batches --input data\splits\test2.csv --run data\llm_labels\test2
python src\labels.py build
python src\fewshot.py r2-sheet                 # round-2 candidates; a person types ok = 1/0, then: python src\fewshot.py r2
```
All steps use seed 8; CPU reruns are identical, GPU reruns close but not bit-identical.

Cleanup + demo (Dec 13, after the report was written): removed files the reported results don't use: the four old
notebooks (`notebooks/colab_runs/`, superseded by pipeline.ipynb), `annotation/old/`, the never-filled blind probe sheets
(`annotation/probes_blind_*.csv`), Claude's probe consistency check (`annotation/probes_check_claude.csv`), and figures 3–8
with their code (the report uses only fig1 and fig2; the tables stay). `experiment.py report` reproduces every table and
both figures byte-identically. Added `src/demo.py` + `notebooks/demo.ipynb` for the code review: rules, LR (app labels),
LoRA 1.5B (app labels; on a GPU under 12 GB it loads in fp16) and zero-shot 7B or 1.5B for the probe-only signals label
13 test messages + 3 probes (or `--text`) at the frozen round-2 thresholds. Checked locally (RTX 2060): live vs saved test
scores LR 5e-07, LoRA 1.5B 0.009, zero-shot 1.5B 0.009; the 7B option needs 16 GB (only its code path was checked, with
the 1.5B model standing in).
