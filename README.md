# Social Engineering Detector in Short Messages

Team 8 · Avi Kodali and Vatsal Malkari · NLP final project, fall 2026

Flags which of eight scam signals a short message shows (urgency, fake authority, information requests, gift offers, too good to be true, age probing, secrecy, platform migration), for a human reviewer, while keeping false alarms on normal chat under 2%.

| Folder | Contents |
|---|---|
| `src/` | `prepare_data.py` (cleaning), `keyword_rules.py` (baseline 1 and training labels), `build_splits.py` (pool + splits), `sample_test250.py` (250-message primary test set), `train_lr.py` (TF-IDF logistic regression, baseline 2), `qwen_prompt.py` (Qwen zero-shot / few-shot yes-no scoring, thresholds, evaluation), `train_lora.py` (LoRA fine-tune with a classification head), `llm_label.py` (labeling in the Claude and ChatGPT apps: batches, reply checking, consensus, label sheets, agreement, settling), `label_agreement.py` (per-signal kappa table for the test-set labels), `assemble_test_labels.py` (final labels for the 250), `score_baselines.py` (rules + LR on any labeled or normal set), `build_fewshot.py` (frozen few-shot examples), `bootstrap_ci.py` (95% bootstrap intervals for the test results), `data_report.py` (data figures, tables and examples for the report), `results_report.py` (results figures and tables) |
| `notebooks/` | Colab runs of the whole experiment: `01_data_and_baselines` (data check, rules + LR), `02_qwen_validation` (zero-shot, few-shot, LoRA on validation), `03_test_scoring` (test sets, once) |
| `data/raw/` | Nazario_5, UCI SMS Spam Collection, DailyDialog (zipped) |
| `data/processed/` | `messages.csv`: 92,691 cleaned messages |
| `data/splits/` | 2,000-message keyword-labeled pool (train/val/test), held-out normal messages, and the 250-message test set |
| `data/fewshot/` | Frozen few-shot examples (4 Yes + 4 No per signal) and the hand-written probe-only examples |
| `data/probes/` | `probes.csv`: 50 synthetic test messages for the probe-only signals |
| `data/labels/` | `test250_final.csv`: final labels for the 250 (human check set, app consensus, reviewed rows) |
| `data/llm_labels/` | App labeling runs (pilot, test250, poolval = the 200 validation messages): batches, replies, consensus, review |
| `report/data/` | Data section draft for the report and slides (`data_section.md`), all tables (`tables.md`), example messages (`examples.md`), figures (`figs/`); made by `src/data_report.py` |
| `report/results/` | Results figures (`figs/`) and the numbers behind them (`tables.md`); made by `src/results_report.py` |
| `results/` | LR model results and timing; per Qwen method (`zeroshot/`, `fewshot/`, `lora/` with the adapter) the scores, frozen thresholds and evaluations; `baselines/` (rules + LR on the 250); `bootstrap/` (intervals); comparison and cost tables; `label_agreement.csv` (per-signal kappa for the test-set labels) |
| `annotation/` | 30 pilot messages; `llm_guide.md`, the annotation guide as given to the labeling LLMs; the 60-message blind check (both sheets, agreement, settle sheet, final labels: `check60_*.csv`); `rules_changelog.md` |

Run on Colab: open the notebooks in order (setup notes inside each). Commands for a local run: `CLAUDE.md`. Every step is seeded (8): data and baseline reruns are identical; GPU runs are close but not bit-identical.
