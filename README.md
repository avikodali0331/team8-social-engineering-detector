# Social Engineering Detector in Short Messages

Team 8 · Avi Kodali and Vatsal Malkari 

Flags which of eight scam signals a short message shows (urgency, fake authority, information requests, gift offers, too good to be true, age probing, secrecy, platform migration), for a human reviewer, while keeping false alarms on normal chat under 2%.

## How the results were produced

One pipeline in four stages, run by `src/experiment.py` (on Colab: `notebooks/pipeline.ipynb`, top to bottom):

| Stage | Command | What it does |
|---|---|---|
| 1. Data | `python src/experiment.py data` | Cleans the three corpora into 92,691 short messages, draws every set (pool, normal sets, Test 250, Test 2), builds every label file from the saved chat-app replies and the human decisions, and the few-shot example files. CPU; reproduces the committed files exactly. |
| 2. Validate | `python src/experiment.py validate` | For each method: train, score the tuning set and `normal_val`, set the thresholds (best F1 with a precision floor, then the 2% false-alarm cap). GPU for the Qwen methods (`--cpu`: rules and LR only). |
| 3. Test | `python src/experiment.py test` | Scores the test sets once, with the frozen thresholds. |
| 4. Report | `python src/experiment.py report` | Results tables with 95% group-bootstrap intervals (`results/tables/`) and the two report figures (`report/figures/`). |

`python src/experiment.py list` shows the 15 methods (`METHODS` in `src/experiment.py`) and what is done. Round 1 trains on keyword-rule labels and tunes on the 200 pool validation messages; round 2 tunes everything by 5-fold cross-fitting over pool train + val and trains LR and LoRA on keyword or app labels, plus a 7B arm. Every step skips saved work, so a run can resume.

The committed `results/` and `report/figures/` are one run of this pipeline, top to bottom on a Colab L4 (Dec 12, 2026).
GPU training is seeded but not bit-identical: in repeated runs the rules, LR and every prompted method reproduce
exactly, QLoRA 7B to about 0.001, and LoRA 1.5B moves by up to about 0.02 macro F1 (round-1 LoRA more, when its
near-tied epoch choice flips). To rerun without touching `results/`, pass `--results runs/<name>`.

## Code (`src/`)

| File | Contents |
|---|---|
| `experiment.py` | The method registry and the four stages |
| `common.py` | Signal names, set loading, threshold search and the 2% cap, metrics, group bootstrap |
| `data.py` | Cleaning (`clean`) and every set (`split`) |
| `keyword_rules.py` | Keyword rules v2 (frozen): baseline 1 and the keyword training labels |
| `labels.py` | Labeling in the Claude and ChatGPT apps: paste-ready batches; consensus, final test labels, training labels and agreement tables (`build`) |
| `fewshot.py` | Few-shot examples (round 1; round 2 from a hand-checked candidate sheet) |
| `lr.py` | TF-IDF + logistic regression |
| `prompting.py` | Zero-shot and few-shot yes/no scoring with Qwen2.5-Instruct |
| `lora.py` | LoRA (1.5B) and QLoRA (7B) fine-tuning with a classification head |
| `tune.py` | The threshold policy |
| `evaluate.py` | Results tables |
| `figures.py` | Report figures (Figure 1: data; Figure 2: training vs held-out loss) |
| `demo.py` | Code-review demo: the saved models label a few messages, next to their true labels |

## Folders

| Folder | Contents |
|---|---|
| `data/raw/` | Nazario_5, UCI SMS Spam Collection, DailyDialog (zipped) |
| `data/processed/` | `messages.csv`: the cleaned messages |
| `data/splits/` | The 2,000-message keyword-labeled pool (train / val / test, round-2 `fold`), held-out normal messages, Test 250, Test 2 |
| `data/llm_labels/` | App labeling runs (pilot, test250, poolval, test2, pooltrain): batches, saved replies, per-app labels, consensus, `review.csv` (a person's decisions) |
| `data/labels/` | Final test labels (`test250_final.csv`, `test2_final.csv`), app labels for pool train + val (`pool_app.csv`), summary |
| `data/fewshot/`, `data/fewshot_r2/` | Frozen few-shot examples; the hand-written probe-only examples; round 2's checked candidate sheet |
| `data/probes/` | 50 synthetic messages for the probe-only signals |
| `annotation/` | Pilot messages, the annotation guide as given to the labeling LLMs (`llm_guide.md`), the 60-message blind check (both sheets, settle sheet, final labels), rules changelog |
| `results/` | One folder per method (scores, frozen thresholds, timing, logs, LoRA adapters) and `tables/` |
| `report/` | `figures/` (from `figures.py`) |
| `notebooks/` | `pipeline.ipynb` (the whole experiment on Colab); `demo.ipynb` (the demo on Colab, with the 7B model) |

## Demo

```
python src/demo.py                    # rules + LR label 13 test messages and 3 probes (CPU, seconds)
python src/demo.py --lora             # + LoRA 1.5B trained on app labels (GPU recommended; 6 GB is enough)
python src/demo.py --probes 7b        # + zero-shot 7B for the probe-only signals (16 GB GPU: notebooks/demo.ipynb on Colab)
python src/demo.py --lora --text "Your account will be locked in 24 hours, verify now" --text "see you at 6?"
```
Every method uses its saved model and frozen thresholds; for test messages the summary compares the live scores with
the saved test scores (LR identical; Qwen methods within about 0.01 on another GPU).

Setup: `pip install -r requirements.txt` (and `requirements-llm.txt` for the Qwen methods). Commands, the project's rules and its full history: `CLAUDE.md`. Every step is seeded (8): CPU reruns are identical; GPU runs are close but not bit-identical.
