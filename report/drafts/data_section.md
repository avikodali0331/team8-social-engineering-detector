# Data section: draft for the report and slides (Team 8)

Draft text for the report's Data section, plus a slide plan for the final presentation. Every number comes from
`src/data_report.py`, which also writes `tables.md` (all tables), `examples.md` (example messages) and `figs/` (PNG
figures, 200 dpi). Rerun it after any data or label change: `python src\data_report.py` (with `PYTHONPATH=src`).

---

## 3. Data

### 3.1 Sources

We combine three public corpora so that the scam signals appear in two channels (email and SMS) and the normal
messages cover everyday chat (Table 1):

- **Nazario phishing corpus (Nazario_5, Kaggle).** 1,565 phishing and 1,500 legitimate emails. Phishing emails
  are from 2015–2022; the legitimate emails are older (1992–2008).
- **UCI SMS Spam Collection.** 5,574 text messages: 747 spam and 4,827 ham.
- **DailyDialog.** 102,979 utterances from 13,118 written dialogues about everyday topics.

Emails are split into chunks of at most 60 words, and each subject line becomes its own message. Signals are short
and local, and the models see short inputs. A long email would otherwise mix a scam request with many lines of
boilerplate.

**Table 1. Corpora and cleaning funnel (messages).**

| source | raw (emails chunked) | after cleaning | after exact dedup | final (after near dedup) | groups | median words |
|---|---|---|---|---|---|---|
| Phishing email | 7,520 | 6,446 | 5,115 | 4,710 | 1,471 | 43 |
| SMS spam | 747 | 744 | 598 | 563 | 563 | 25 |
| Legit email | 6,478 | 6,242 | 5,640 | 5,595 | 1,141 | 54 |
| SMS ham | 4,827 | 4,711 | 4,423 | 4,418 | 4,418 | 11 |
| Chat (DailyDialog) | 102,979 | 97,206 | 77,775 | 77,405 | 12,978 | 10 |
| **Total** | 122,551 | 115,349 | 93,551 | **92,691** | 20,571 | 10 |

A *group* is everything that came from one email or one dialogue. Groups are the unit for every split.

### 3.2 Cleaning: removing shortcuts

Most cleaning steps remove a cue that identifies the *source* of a message rather than its content. Without them, a
classifier could learn "this looks like the Nazario inbox" instead of "this message asks for a password".

- **Collection artifacts.** The Nazario phishing emails were all collected in one inbox. Its address or domain
  appeared in about 38% of phishing messages, and the inbox owner's name in about 19% of phishing chunks.
  - Email addresses become `<EMAIL>`, and links and bare domains become `<URL>`.
  - The owner's name is replaced by an ordinary first name.
- **Text normalization.**
  - Unicode is normalized (NFKC), zero-width characters are removed, and curly quotes become straight.
  - DailyDialog's tokenized spacing ("I ' ll") is undone, so chat doesn't look different just because of spacing.
  - HTML entities and leftover tags are stripped.
  - The SMS corpus's own placeholders (such as `&lt;#&gt;`, which occur only in ham) become ordinary values.
  - Typed-out credentials are masked as `<SECRET>`.
- **Filtering.** Non-English text and junk (address lists, CSS) are dropped using the share of ASCII characters and
  of English stopwords. Quoted replies are cut from legitimate emails.
- **Duplicates.** Exact duplicates are removed, and near-duplicates too (MinHash LSH, Jaccard 0.8). DailyDialog
  loses the most (97,206 → 77,405), mainly short repeated turns such as "Thank you."
- **Kept on purpose.** Phone numbers stay in, because premium-rate numbers are a real spam cue.

### 3.3 What the messages look like

![Message length by source](figs/fig1_length_by_source.png)

**Figure 1.** Words per message, by source. Email chunks pile up just below the 60-word cap, and subject lines and
short closing chunks form the peak at 5–10 words. Spam is a narrow band around 25 words (close to the 160-character limit of one SMS).
Ham and chat are short (medians 11 and 10 words).

Length alone separates the sources quite well. This is a reason to compare methods within sources and on balanced
sets (below), and not to read too much into the false-alarm rate on chat alone.

Example messages, one per source (from the pool; see `examples.md` for more):

| source | message | signals |
|---|---|---|
| Phishing email | Violation detected! Email account will be shut down! | Urgency |
| Phishing email | Thank you for your attention to this matter. We value your membership. | none |
| SMS spam | For your chance to WIN a FREE Bluetooth Headset then simply reply back with "ADP" | Gift offer |
| Legit email | Either this should be worked out and fixed, or the todo item should be removed (with a good reason as to why). | none |
| SMS ham | Cheers for the card ... Is it that time of year already? | none |
| Chat | Yes, I have too much work to do at the moment. | none |

The second phishing example matters. After chunking, many phishing chunks are footers or pleasantries with no
signal. A message's *source* is therefore not its label, which is why we label signals per message instead of using
"phishing vs legit" as the target.

### 3.4 Experiment sets

![Sources in each experiment set](figs/fig2_set_composition.png)

**Figure 2.** Source mix of each set. Pool and test sets oversample scam sources. The normal sets are SMS ham and
chat only.

- **Pool (2,000).** Sampled from the cleaned data with scam sources oversampled: 800 phishing, 450 spam, 250 each
  of legit email, ham and chat.
  - Split 1,599 / 200 / 201 into train / validation / test.
  - The split is by group, so chunks of one email never cross splits, and stratified by signal.
  - Train is used to fit LR and LoRA and to draw the few-shot examples.
  - Validation picks LR's C, the LoRA epoch and all thresholds.
- **Normal val / normal test (1,000 each).** Held-out SMS ham and DailyDialog messages, all treated as normal. They
  measure false alarms: thresholds are capped so that at most 2% of normal val is flagged, and normal test reports
  the final rate.
  - Limitation: these sets contain no legitimate email, so the cap says nothing about false alarms on work email.
- **Test 250 (primary test set).** 250 messages from 244 groups not used anywhere else.
  - Composition: 100 phishing, all 105 remaining spam, and 15 each of legit email, ham and chat.
  - Picked by source only, never by rule or model scores, so the selection doesn't favor any method.
- **Probes (50).** Synthetic messages written by Claude for the three probe-only signals (age probing, secrecy,
  platform migration), which are almost absent from the public corpora.
  - 27 messages carry a probe signal; 23 are near misses (for example "How old was your dog when you adopted
    him?") or scams with only trained signals.
  - No probe is a near-copy of any corpus message (maximum word Jaccard 0.38).

The 30 pilot messages used to write the annotation guide, and their 31 groups, are excluded from every set.

### 3.5 Labels

There are three kinds of labels, and the difference between them is a result in itself.

1. **Keyword rules (pool train/val/test).** Rules v2 (`src/keyword_rules.py`), frozen before labeling. Cheap and
   consistent, but they only see surface words.
2. **App consensus (pool val, test 250).**
   - Claude (Opus 5.5) and ChatGPT (GPT-6.2 Thinking) each label every message with the frozen annotation guide, in
     batches of 25.
   - A cell counts when both apps agree. Otherwise it is blank: left out of tuning on pool val, and decided by a
     person on the test set.
   - The apps are annotators only, never one of the compared methods.
3. **Human labels (60 of the test 250).** Both team members labeled 60 messages blind, before seeing any app
   output, then settled every disagreement against the guide.

**Table 3 (excerpt). Positives per signal.**

| set | Urgency | Fake authority | Info request | Gift offer | Too good to be true |
|---|---|---|---|---|---|
| Pool train (keyword, 1,599) | 177 | 233 | 148 | 116 | 89 |
| Pool val (keyword, 200) | 22 | 30 | 18 | 14 | 11 |
| Pool val (app consensus; positives / labeled) | 43 / 181 | 42 / 184 | 31 / 189 | 23 / 194 | 7 / 197 |
| Test 250 (final) | 71 | 70 | 47 | 59 | 29 |
| Check 60 (settled human) | 16 | 16 | 10 | 11 | 12 |

The probe-only signals barely occur in the public data: 1 age-probing positive in the test 250 and 1 each of age
probing and platform migration in pool val. That is why they are measured on the probes (11 age probing, 11 secrecy,
12 platform migration).

![Keyword rules vs app consensus](figs/fig3_rules_vs_apps_poolval.png)

**Figure 3.** On the same 200 validation messages, the keyword rules find far fewer positives than the guide-based
app labels on four of the five signals: urgency 19 vs 43, fake authority 29 vs 42, info request 17 vs 31, gift
offer 14 vs 23. Agreement between the two labelings is 0.83–0.98 per signal (kappa 0.43–0.74).

Almost all disagreements are rules *missing* a signal (66 cells) rather than rules *over-firing* (8 cells):

| message | signal | rules | apps | why |
|---|---|---|---|---|
| Verify `<EMAIL>` before it's suspended | Urgency | 0 | 1 | threat of suspension, no urgency keyword |
| Dropbox account expiring soon take note | Fake authority | 0 | 1 | brand impersonation without the rules' words |
| CAUTION: Intended recipients should NOT use email communication for emergent or urgent health care matters. | Urgency | 1 | 0 | "urgent", but the message asks the reader to do nothing for the sender |

The third row is the guide's core rule at work: a signal counts only when the message uses it to get the reader to
act for the sender. Keywords can't see that. This matters for the experiment:
- LR and LoRA are trained on keyword labels, so they learn the rules' blind spots.
- Measured against keyword labels, every method looked worse than it is (ranking quality rose for every method
  when we switched validation to the app labels).
- So we tune and test against guide-based labels.

![Label agreement](figs/fig4_label_agreement.png)

**Figure 4 (label quality).** Cohen's kappa per signal.
- **Two humans** labeling alone agree only moderately (0.34–0.67). The signals are subjective at the boundary, and
  Avi marked more positives on four signals while Vatsal marked more too-good-to-be-true.
- **Claude and ChatGPT** agree almost perfectly with each other: 0.90–1.00 on the 250, 0.93–1.00 on pool val.
- **The app consensus** matches the settled human labels with kappa 0.83–1.00 on four signals, and 0.64 on
  too-good-to-be-true (humans 12 positives, consensus 8).
- One caveat: a guide ruling ("update your account" is an information request) came from settling these 60, so the
  agreement on info request is somewhat optimistic.
- Of the 190 test messages labeled by the apps, 24.7% needed a person to decide at least one cell.

### 3.6 Signal distribution in the test set

![Test 250 positives by source](figs/fig5_test250_by_source.png)

**Figure 5.** The two scam channels carry different signals.
- **Phishing email** is about authority and information: 63 of 70 fake-authority and 41 of 47 info-request
  positives.
- **SMS spam** is about rewards: 58 of 59 gift-offer and all 29 too-good-to-be-true positives.
- **Urgency** appears in both (42 phishing, 29 spam).
- No legit email, ham or chat message in the test 250 carries a signal.

![Co-occurrence](figs/fig6_test250_cooccurrence.png)

**Figure 6.** Signals cluster.
- 84 of the 149 messages with any signal show two or more.
- Fake authority and info request go together (39 messages), as do gift offer and too-good-to-be-true (23), and
  urgency joins both families.
- 101 messages show no trained signal. 45 of them are the normal-source messages. The other 56 are split evenly:
  28 phishing chunks (footers and bare subject lines such as "Your parcel has arrived") and 28 spam ads that sell
  something (dating lines, ringtones) without any of the five signals.

Because signals co-occur, a model can score well on one signal by detecting "scam-like" text in general. Per-signal
precision, and the near misses among the probes, test whether a method separates the signals.

### 3.7 Limitations of the data

- **Era confound.** Phishing emails are from 2015–2022, legitimate emails from 1992–2008. Vocabulary such as
  product names can reveal the class.
- **Normal sets** contain no legitimate email, and DailyDialog is scripted, cleaner than real chat.
- **Spam templates.** The SMS corpus repeats prize templates. Near-duplicates are removed at Jaccard 0.8, but
  looser variants remain across train and test (4 of the 40 trained few-shot examples resemble test messages).
- **Small sets.** Validation has 7–43 positives per signal (too-good-to-be-true only 7), and the test 250 has
  29–71. Differences of a few points between methods are within noise.
- **Synthetic probes.** The probes and their labels were written by Claude, with no human check.

---

## Slide plan (final presentation, data part: about 2 minutes, 3 slides)

1. **"Where the messages come from."** Figure 2 (set composition) on the left. On the right, three bullets:
   - 3 corpora → 92,691 messages after cleaning.
   - Cleaning removes source shortcuts (one example: the phishing inbox's address in 38% of phishing).
   - Splits by email/dialogue.
   Speaker note: mention the normal sets used for the 2% cap.
2. **"Two ways to label: keywords miss many signals."** Figure 3, plus the three-row rules-vs-apps example table.
   Takeaway: keyword labels under-count, so we validate and test on guide-based labels.
3. **"What the test set looks like."** Figure 5 (by source) with one example per signal from `examples.md`.
   - One line on co-occurrence (most scam messages have 2+ signals).
   - One line on label quality (humans κ 0.34–0.67; apps vs settled humans κ 0.64–1.00).

Backup slides: Figure 1 (lengths), Figure 6 (co-occurrence), Table 1 (cleaning funnel), the probe examples.
