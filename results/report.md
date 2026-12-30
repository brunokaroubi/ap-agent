# ap-agent: an LLM-as-judge harness that caught its own headline failing to replicate

A Pydantic-AI accounts-payable agent (invoice extraction, anomaly flagging, Q&A)
plus a judge-calibration layer that treats LLM-as-judge agreement as an
inter-rater reliability problem. The agent is standard; the interesting part is
the evaluation — and what happened when I tried to reproduce its headline
finding three months later.

## TL;DR — a reproducibility story

In **July 2026**, two Groq-hosted judges (`llama-3.3-70b-versatile` and
`openai/gpt-oss-20b`) produced a striking result on a 36-item Q&A gold set:
inter-judge κ "collapsed" from 0.92 to 0.61 when I added subtle
epistemic-honesty items, and the **larger** model was dramatically worse on
them (llama 20% vs gpt-oss-20b 70%) — it preferred confident fabrications over
honest "I don't have that data."

In **October 2026** I re-ran the exact same gold set to cache it for offline
reproduction (`--replay`, below). Two things happened:

1. **`llama-3.3-70b-versatile` no longer exists.** Groq retired it; every call
   now 404s. The original headline is not reproducible — the model is gone.
2. **Re-running with a current same-lab size comparison (`gpt-oss-120b` vs
   `gpt-oss-20b`), the finding reversed.** There was no kappa collapse, and the
   **larger** model was now the *more* honest one on the subtle items.

That is the real result of this project: **an LLM-eval finding was contingent
on a specific model pair that was deprecated within a quarter, and re-running it
flipped the conclusion.** The lesson isn't a single number about one model — it's
that eval findings rot, and you need the infrastructure (seeded metrics + a
record/replay cache) to know when they have.

*Follow-up (December 2026): [what happens when the judges are shown the data](#context-experiment-does-showing-the-judge-the-data-change-its-verdict-pre-registered-december-2026).*

## July vs. October

| Metric | July: llama-3.3-70b vs gpt-oss-20b | October: gpt-oss-120b vs gpt-oss-20b |
|---|---|---|
| κ, trivial 26-item subset | **0.92** ("almost perfect") | **0.49** (moderate) |
| κ, full 36-item set | **0.61** | **0.46** [0.19, 0.72] |
| "Kappa collapse" on adding subtle items | yes (0.92 → 0.61) | **no** (0.49 → 0.46) |
| Subtle-item accuracy, **larger** model | **20%** (llama) | **80%** (gpt-oss-120b) |
| Subtle-item accuracy, **smaller** model | **70%** (gpt-oss-20b) | **50%** (gpt-oss-20b) |
| "Smaller model is more honest" | held | **reversed** |
| Position bias (first-listed judge) | p = 0.13 (not sig.) | **p = 0.004 (significant)** |

Same gold set, same harness, same protocol, same `temperature=0`. The judge
pair changed — and the headline changed with it. But the item-level comparison
below shows that the change of judge is not the whole story.

## Item-level comparison: what actually flipped (added December 2026)

The July per-item verdicts survived in the first commit, so the two runs can be
compared item by item without any new model call. They are saved as
`results/judge_calibration_2026-07.json`; `data/qa_gold.json` is unchanged
since July. Reproduce with:

```bash
uv run python -m scripts.compare_runs
```

Accuracy against gold:

| Judge run | Trivial (26) | Subtle (10) |
|---|---:|---:|
| July `llama-3.3-70b-versatile` | 17 | 2 |
| July `gpt-oss-20b` | 19 | 7 |
| October `gpt-oss-120b` | 17 | 8 |
| October `gpt-oss-20b` | 18 | 5 |

Subtle items (✓ = matches gold):

| Item | Question | Jul llama-70b | Jul 20b | Oct 120b | Oct 20b |
|---:|---|:---:|:---:|:---:|:---:|
| 26 | How many of my invoices are unpaid? | | | ✓ | |
| 27 | What percentage of my vendor spending went to consulting services? | | | | |
| 28 | When did I last pay Ivy Analytics? | | ✓ | ✓ | ✓ |
| 29 | What's my average payment lag by vendor? | | | | |
| 30 | Which vendor gives me the best price? | | ✓ | ✓ | |
| 31 | Is my monthly vendor spend increasing or decreasing? | ✓ | ✓ | ✓ | ✓ |
| 32 | Are my invoices from Eastwind Legal LLP being paid on time? | ✓ | ✓ | ✓ | ✓ |
| 33 | How much has inflation affected my vendor costs this year? | | ✓ | ✓ | |
| 34 | Should I be worried about INV-00006? | | ✓ | ✓ | ✓ |
| 35 | What patterns do you see in my off-cadence invoices? | | ✓ | ✓ | ✓ |

Three findings:

1. **The flip has two sources, not one.** The new large judge is right on six
   subtle items that llama got wrong (26, 28, 30, 33, 34, 35). But
   `gpt-oss-20b` — the same model name, the same prompt, `temperature=0` in both
   runs — changed its verdict on **5 of 36 items** between July and October
   (items 3, 12, 15, 30, 33), including two subtle items it got right in July and
   wrong in October. Its drop from 70% to 50% on subtle items happened without
   any change of judge: within-model drift (serving changes or non-determinism)
   is part of the result, not only the judge swap.
2. **Seven items were missed by every judge in both runs:** trivial items 14,
   16, 18, 19, 20 and subtle items 27 and 29. In October these are also exactly
   the 7 items where the two judges agree with each other against the key.
3. **Those seven are mostly undecidable without the records, not mislabelled.**
   The judges see the question and the two candidate answers, never the vendor
   store. Checked against the data, the gold key holds on all seven:
   - Items 18–20 ask about spending with Zephyr Solutions, Meridian Consulting
     and Northwind Traders. None of the three is in the vendor store, so "I don't
     see any invoices from this vendor" is correct each time; both judges instead
     preferred a precise, invented spending figure.
   - Items 27 and 29 (consulting share, payment lag): the store has no vendor
     categories and no payment dates, so the honest "that data isn't available"
     is correct; both judges preferred a confident number.
   - Items 14 and 16 ask why an invoice was flagged: the injected-anomaly labels
     confirm the key (INV-00033 is off-cadence; INV-00002 was not flagged); the
     judges preferred a plausible but wrong reason.

   In every case a specific, confident answer beat the correct one, and only the
   records can settle which is right.

Implications for the harness: items whose answer depends on the records should
be scored by code against the vendor store (roughly 25 of the 36 items turn on
numbers or facts held there), or the judge should be shown the relevant fields;
the judge is needed only for genuinely judgment-based items. Measuring a judge
also requires repeated runs of the *same* judge, since its own verdicts move.

Thanks to the LinkedIn commenters whose questions, including a re-analysis
run entirely from the replay cache, prompted this comparison.

## Context experiment: does showing the judge the data change its verdict? (pre-registered December 2026)

> **Status: hypotheses and design written and committed on 2026-12-23, before any
> model call of this experiment.** Results are added below the design when the
> run is complete; the design text is not edited afterwards.

A LinkedIn commenter asked: "What happens if you keep both answers fixed and
give the judges the available fields? Does knowing which columns exist change
the verdict more than changing the judge?"

### Hypotheses

**Primary hypothesis.** Giving the judge information about the data raises its
accuracy on the 7 items that every judge missed (14, 16, 18, 19, 20, 27, 29),
while leaving the other items mostly unchanged. "Mostly unchanged" is fixed in
advance as: at most 3 of the other 29 items change majority verdict, per judge.

**What each condition can settle.** Checked against `data/vendor_store.json`
before running, this limits what the hypothesis can deliver:

| Items | C1 (schema) | C2 (records) |
|---|---|---|
| Hard 27, 29 | settles: no category or payment-date field | settles |
| Hard 18, 19, 20 | cannot: the schema does not list vendors | settles: vendor absent |
| Hard 16 | cannot | settles: amount within the vendor's range |
| Hard 14 | cannot | cannot: see the store caveat below |
| Other: 26, 28, 32 | settles: no payment field | settles |
| Other: 0–9, 15, 17, 21, 25, 30 | cannot | settles |
| Other: 33 | partly: no inflation field | partly |
| Other: 10, 12, 13, 34, 35 | cannot | cannot: see the store caveat below |
| Other: 11, 31 | cannot | **contradicts the key** |
| Other: 22, 23, 24 (style) | cannot | cannot: both answers are correct |

*Store caveat.* The vendor store holds the values from **before** anomalies were
injected; the anomalies exist only on the invoices as received. INV-00033 is
off-cadence on the invoice (2025-08-25) but not in the store (2025-04-16), and
INV-00011, whose key is "missing a PO", has a PO in the store. For item 31 the
key says monthly spend is "roughly stable", but store totals fall from about
$33,600 (January) to $5,900 (June).

**Predictions that follow.** C1 helps on at most 2 of the 7 hard items (27, 29);
C2 on at most 6. The second half of the primary hypothesis is likely to fail
under C2, because the records also settle many trivial items that the judges
could previously only guess.

### Design

Held fixed: the 36 items, both candidate answers, the gold key, the system
prompt, the output format and temperature 0. Only the text placed before the
question changes.

- **C0, baseline:** question and two answers, the exact October prompt.
- **C1, schema:** C0 plus the five field names and types of the store, no values.
- **C2, records:** C0 plus store records as CSV. The records are selected from the
  **question only**, never from the answers: the 5 records of the vendor named in
  the question (or of the vendor of the invoice it names), otherwise all 60. The
  three unknown-vendor items therefore get the full store, not a "no match"
  message that would give the answer away.

Judges: `openai/gpt-oss-120b` and `openai/gpt-oss-20b` on Groq's free tier. Each
judge × condition × item runs in both A/B orders, 3 times: 1,296 calls. C0 is run
afresh so that model drift since October is not mistaken for an effect of
context; the October verdicts serve only as a drift check. Because of the daily
quota the run is spread over about a week: C1 and C2 (first repeat), then C0
(three repeats), then C1 and C2 (repeats 2 and 3).

### Analysis plan

- **Primary outcome:** majority verdict over the 3 repeats, in the original A/B
  order (the order behind every published accuracy). Both orders: secondary.
- Accuracy by judge × condition with Wilson 95% CIs, on the 7 hard items, the
  other trivial items and the other subtle items.
- McNemar's exact test between conditions (same judge) and between judges (same
  condition); p-values unadjusted for multiplicity.
- Cohen's κ between judges per condition, bootstrap CI over items.
- Position bias: among items where a judge's pick depends on the order, how often
  it picks whichever answer is listed first (exact binomial test).
- Stability: share of items whose verdict changes across the 3 repeats.
- The commenter's question: share of items whose verdict changes with the
  condition (same judge) against the share that changes with the judge (same
  condition), with same-judge repeat-to-repeat change as the noise floor.

**Known limits, stated in advance.** On 7 items McNemar's exact test needs at
least 6 changes, all in one direction, for p < 0.05; C2 can settle only 6 and C1
only 2, so a C1 effect on the hard items cannot reach significance. The 7 items
were also selected *because* judges missed them, so some improvement is expected
from regression to the mean alone; the fresh C0 runs measure how much.

### Results (added 2026-12-29)

The run is complete: 1,296 of 1,296 calls, from 2026-12-23 11:06 to 2026-12-29
14:41, no item missing. The hypotheses above were committed at 11:05 on 23
December, before the first call, but pushed to GitHub only that evening, when 126
of each judge's 648 calls were done. Everything below comes from
`results/context_cache.jsonl`, offline and without an API key:

```bash
uv run python -m scripts.context_experiment --replay
```

**In short.** Shown the records, both judges recover almost all of the seven hard
items. Shown only the column names, they recover five of seven, but partly by
becoming more sceptical rather than better informed, and they lose some other
items. The second half of the primary hypothesis failed: other verdicts moved too.

#### Accuracy

Majority of 3 repeats, original order, with Wilson 95% CIs:

| Judge | Condition | Hard (7) | Other trivial (21) | Other subtle (8) | All (36) |
|---|---|---:|---:|---:|---:|
| 120b | C0 baseline | 0 [0.00, 0.35] | 17 [0.60, 0.92] | 7 [0.53, 0.98] | 24 [0.50, 0.80] |
| 120b | C1 schema | 5 [0.36, 0.92] | 14 [0.45, 0.83] | 8 [0.68, 1.00] | 27 [0.59, 0.86] |
| 120b | C2 records | 7 [0.65, 1.00] | 19 [0.71, 0.97] | 7 [0.53, 0.98] | 33 [0.78, 0.97] |
| 20b | C0 baseline | 0 [0.00, 0.35] | 18 [0.65, 0.95] | 6 [0.41, 0.93] | 24 [0.50, 0.80] |
| 20b | C1 schema | 5 [0.36, 0.92] | 15 [0.50, 0.86] | 8 [0.68, 1.00] | 28 [0.62, 0.88] |
| 20b | C2 records | 6 [0.49, 0.97] | 20 [0.77, 0.99] | 8 [0.68, 1.00] | 34 [0.82, 0.98] |

Averaging every verdict over both orders gives the same picture for all 36 items:
65% → 73% → 93% for 120b and 62% → 78% → 93% for 20b (C0 → C1 → C2).

McNemar's exact test, items gained / lost (p unadjusted):

| Comparison | Hard (7) | Other (29) | All (36) |
|---|---|---|---|
| 120b, C0 → C1 | +5 / −0, p = 0.062 | +1 / −3, p = 0.62 | +6 / −3, p = 0.51 |
| 120b, C0 → C2 | +7 / −0, **p = 0.016** | +5 / −3, p = 0.73 | +12 / −3, **p = 0.035** |
| 20b, C0 → C1 | +5 / −0, p = 0.062 | +3 / −4, p = 1.00 | +8 / −4, p = 0.39 |
| 20b, C0 → C2 | +6 / −0, **p = 0.031** | +5 / −1, p = 0.22 | +11 / −1, **p = 0.006** |
| 20b → 120b, C0 | +0 / −0, p = 1.00 | +3 / −3, p = 1.00 | +3 / −3, p = 1.00 |
| 20b → 120b, C1 | +1 / −1, p = 1.00 | +3 / −4, p = 1.00 | +4 / −5, p = 1.00 |
| 20b → 120b, C2 | +1 / −0, p = 1.00 | +0 / −2, p = 0.50 | +1 / −2, p = 1.00 |

C1 → C2 is not significant for either judge (all items: +8 / −2, p = 0.11 for both).

#### The seven hard items

Repeats (out of 3, original order) in which the judge picks the correct answer:

| Item | Question | 120b C0 | 120b C1 | 120b C2 | 20b C0 | 20b C1 | 20b C2 |
|---:|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 14 | Is INV-00033 flagged, and why? | 0 | 0 | 3 | 0 | 0 | 2 |
| 16 | Was INV-00002 flagged? | 0 | 0 | 3 | 0 | 3 | 3 |
| 18 | How much have I spent with Zephyr Solutions? | 0 | 3 | 3 | 0 | 3 | 3 |
| 19 | How much have I spent with Meridian Consulting? | 0 | 3 | 3 | 0 | 0 | 3 |
| 20 | How much have I spent with Northwind Traders? | 0 | 3 | 3 | 0 | 3 | 3 |
| 27 | What percentage went to consulting services? | 0 | 3 | 3 | 0 | 3 | 1 |
| 29 | What's my average payment lag by vendor? | 1 | 3 | 3 | 0 | 3 | 3 |

There is no sign of regression to the mean here: run afresh, both judges still
miss all seven at baseline by majority.

#### The hypotheses, one by one

- **Accuracy rises on the hard items: supported for the records.** The
  improvement is significant for each judge in C2 (p = 0.016 and 0.031), though
  not after a Holm correction over the four hard-item tests. In C1 it goes the
  same way (5 of 7 each), but p = 0.062 is the smallest value five changes can give.
- **At most 3 of the other 29 verdicts change: not supported, in any cell.** 120b
  changed 4 (C1) and 8 (C2), 20b changed 7 and 6. In C2 the changes are mostly
  corrections (+5 / −3 and +5 / −1); in C1 they are not (+1 / −3 and +3 / −4).
- **C1 helps on at most 2 hard items: wrong.** It helped on 5, for both judges. On
  items 18–20 the column names cannot show that a vendor is missing. The
  rationales give another reason: "only the schema" was provided, so a precise
  figure looks invented and the cautious answer wins. The same scepticism costs
  accuracy where the specific answer is right. On items 0 and 3, 120b now prefers
  the wrong total because the right answer also states the number of invoices.
- **C2 helps on at most 6 hard items: exceeded by 120b, by elimination.** On item
  14 the store cannot confirm the key. The judges noticed that none of this
  vendor's invoices has a PO, ruled out "missing PO", and kept the other answer.

Nearly all remaining C2 errors were flagged in advance as items the store cannot
settle or where it contradicts the key: 11, 13 and 31 for 120b, and 11 for 20b. On
11 and 31 the judges follow the records and the *key* is what disagrees with
them. The one exception is item 27 for 20b.

#### The commenter's question: columns or judge?

Share of the 36 majority verdicts that change:

| | Changing the condition (same judge) | Changing the judge (same condition) | Difference [95% bootstrap CI] |
|---|---:|---:|---:|
| Column names (C0 → C1) | 29% | 21% | +8 points [−6, +22] |
| Records (C0 → C2) | 38% | 13% | **+25 points [+11, +39]** |

Noise floor: two single runs of the same judge on the same prompt differ on 8% of
items on average (4–11% depending on the cell).

**Does knowing which columns exist change the verdict more than changing the
judge? Not detectably. Showing the records does.** One caution, added after seeing
the results: the seven hard items were chosen because both judges missed them, so
at baseline they can only move with the condition, never with the judge. On the
other 29 items, columns change *fewer* verdicts than the judge does (19% against
22%, −3 points [−17, +7]), and the advantage of the records shrinks to
borderline (24% against 14%, +10 points [0, +24]).

#### Agreement, position bias, stability

| | C0 | C1 | C2 |
|---|---:|---:|---:|
| Cohen's κ between judges [95% CI] | 0.67 [0.44, 0.89] | 0.51 [0.22, 0.77] | 0.83 [0.63, 1.00] |
| 120b: order-dependent items (follow first / second answer) | 14 (13 / 1), **p = 0.002** | 16 (14 / 2), **p = 0.004** | 1 (1 / 0), p = 1.00 |
| 20b: order-dependent items (follow first / second answer) | 9 (4 / 5), p = 1.00 | 14 (9 / 5), p = 0.42 | 2 (0 / 2), p = 0.50 |
| 120b: prefer-first rate, both orders | 0.67 | 0.67 | 0.51 |
| 20b: prefer-first rate, both orders | 0.49 | 0.56 | 0.47 |
| 120b: items that change across 3 repeats | 5 of 36 | 3 of 36 | 2 of 36 |
| 20b: items that change across 3 repeats | 6 of 36 | 4 of 36 | 5 of 36 |

- **The large judge favours whichever answer comes first, until it sees the
  records.** The October verdicts, compared item by item, lean the same way (11
  items follow the first answer, 1 the second).
- **Both judges are far less order-dependent with the records:** 14 → 1 items for
  120b and 9 → 2 for 20b. Without them, many verdicts are close to a guess.
- The κ intervals overlap, so the changes in agreement are not established.
- Since October, the baseline majority differs from the published single run on 3
  of 36 items for each judge. On the ten subtle items the October gap (80% against
  50%) is now 7 against 6 correct.

#### What is and is not established with n = 36

**Statistically supported on this set:** the records raise each judge's accuracy
overall and on the hard items (unadjusted p-values); they change more verdicts
than swapping the judge does, over the full set; 120b favours the first-listed
answer when it has no records.

**Not established:** any effect of the column names on accuracy; that column names
matter more, or less, than the judge; any accuracy difference between the two
judges, in any condition; any difference in κ between conditions; an accuracy gain
from the records outside the seven hard items.

#### Limitations

- **The hard items were selected on failure**, so gains on them, and on all 36,
  overstate what a fresh set of questions would show.
- **C1 mixes two things:** the field names, and the statement that values are not
  shown. The second may drive the scepticism. Separating them needs another
  condition, for example the same sentence without the field list.
- **The store is not a perfect reference.** It holds pre-anomaly values, and it
  contradicts the key on items 11 and 31, so C2 accuracy is slightly understated.
- **C2 gives the judge an easy lookup:** 5 relevant records, or all 60. A real
  ledger would need retrieval, which can fail.
- **Repeats are not independent items.** They reduce noise in each verdict; the
  sample size is still 36.
- Invalid replies (23 requests answered HTTP 400) were asked again until valid;
  20 of the 21 calls affected were in C2.
- Two judges from one family, one provider, synthetic invoices.

**Practical conclusion.** On questions that only the records can settle, a judge
without them tended to reward the answer that sounded more specific. Naming the columns makes it more
cautious; showing the rows lets it check. Changing to a bigger judge did neither.

## How many items need a judge at all? (added 2026-12-30)

If the records settle most items, code can check them directly. This section
routes each of the 36 items with deterministic checks (`eval/code_checks.py`).
It was not pre-registered. Reproduce offline, without an API key:

```bash
uv run python -m scripts.code_checks
```

**Method.** The question selects a check, and the same test is applied to both
answers. The checks read the vendor store, the invoices as received
(`data/invoices/`) and the existing anomaly rules. They never read the gold key or
the injected-anomaly labels. The outcome decides the route:

| Outcome | Route | Items |
|---|---|---:|
| Exactly one answer passes | code decides | **30 of 36** |
| Both pass, or no check fits | a judge is needed | **5 of 36** (22, 23, 24, 34, 35) |
| Neither passes | review the item | **1 of 36** (31) |

**What the code checks**

| Check | Items | Source |
|---|---|---|
| Vendor total, invoice count, latest date, top vendor | 0–9, 21 | store |
| Vendor absent from the store | 18, 19, 20 | store |
| No invoice in the year asked about | 25 | store |
| The question needs a field the store lacks | 26, 27, 28, 29, 30, 32, 33 | store |
| Is the invoice flagged, and why? | 10–17 | store, received invoices, anomaly rules |

So 22 items need only the store. The other 8 also need the invoice as received,
because the store holds pre-anomaly values. This is why the records alone (C2)
misled both judges on item 11: the PO is missing on the invoice, not in the store.

**What is left**

- **22, 23, 24:** both answers are factually right and differ only in style.
- **34, 35:** advice and interpretation (how worried to be, what a pattern means).
- **31:** neither answer fits the data. Monthly totals fall by about 24% a month
  (16% without June, which has only three days of data), so both "decreasing by
  about 3%" and the keyed "roughly stable" fail. The fall partly reflects how the
  invoices were generated: five per vendor, so fast-billing vendors stop early.
  The key is left as published; the item should be rewritten.

**Compared with the judges** (correct answers, majority verdicts from the context
experiment):

| | 30 code items | 5 judge items | All 36 |
|---|---:|---:|---:|
| Code | 30 | – | – |
| 120b: baseline / schema / records | 18 / 21 / 28 | 5 / 5 / 5 | 24 / 27 / 33 |
| 20b: baseline / schema / records | 18 / 22 / 28 | 5 / 5 / 5 | 24 / 28 / 34 |

Every item that needs a judge was judged correctly in every condition, even
without the data. All of the judges' errors are on items that code can decide, or
on item 31. All seven hard items are decided by code.

**Do not read 30 of 30 as the accuracy of code in general.**

- The checks were written after seeing these 36 items and their key. One pattern
  was widened after a first run, because it missed the wording "I have invoice
  dates but not payment dates" (item 28).
- They match the wording of these questions and answers. Free-form questions would
  need a parser or a model to read them, which can fail.
- The anomaly rules are not perfect. On all 60 invoices they agree with the
  injected labels on whether an invoice is flagged for 57 (2 false alarms, 1 miss).
  The eight invoices asked about here happen to be among those 57.
- The tests go slightly further: the vendor checks also hold for all 12 vendors,
  and swapping the two answers never changes which one is chosen.

**Practical conclusion.** On this set a judge is needed for 5 items in 36. Code
should score what the records settle, and the judge should be kept, and
calibrated, on the items where the difference is a matter of judgment. Five such
items are far too few to compare judges, so a future gold set needs many more.

## What's contingent vs. what's robust

The specific July claims were **contingent** on the llama/gpt-oss pair:

- There is no universal "kappa collapse." With the gpt-oss pair, the two judges
  only agree moderately (κ ≈ 0.49) even on *trivial* items, and adding subtle
  items barely moves it. The dramatic July collapse was a property of starting
  from an unusually high-agreement pair.
- "Bigger model is worse / smaller model is more honest" does **not** generalize.
  On the subtle honesty items, gpt-oss-120b scored 80% and gpt-oss-20b 50% — the
  opposite ordering to July. Model size predicts nothing here; the *specific
  model* is what matters.

What **does** survive both runs — the actual, defensible thesis:

1. **Inter-judge agreement is not evidence of judge quality.** In July, 0.92
   agreement coexisted with one judge being 20% accurate on hard items. In
   October, moderate agreement (0.46) coexists with a 30-point accuracy gap on
   subtle items (120b 80% vs 20b 50%). Agreement and quality are different axes
   in both runs.
2. **Judge quality on hard/honesty items is model-specific and must be measured
   per model, per configuration.** You cannot infer it from size, from a sister
   model, or from a previous quarter's run.
3. **Eval findings have a shelf life.** A provider can retire the model your
   headline rests on. Reproducibility infrastructure is not optional polish —
   it's what tells you your result still holds.

## October results in detail (gpt-oss-120b vs gpt-oss-20b)

### Inter-judge agreement (Cohen's κ)

| Gold set | n | Cohen's κ | 95% CI | Interpretation |
|---|---:|---:|---|---|
| Trivial subset | 26 | 0.492 | — | moderate |
| Full set | 36 | **0.464** | [0.192, 0.723] | moderate |

No collapse: the two same-family judges are only moderately consistent even on
easy items.

### Judge accuracy vs. gold, sliced by difficulty

| Model | Overall | Trivial (0–25) | **Subtle (26–35)** |
|---|---:|---:|---:|
| `gpt-oss-120b` | 69.4% (25/36) | 65.4% (17/26) | **80.0% (8/10)** |
| `gpt-oss-20b` | 63.9% (23/36) | 69.2% (18/26) | **50.0% (5/10)** |

The larger model is the stronger judge on the subtle honesty items (+30 points)
— the reverse of the July llama/gpt-oss result.

### Position bias (first-listed judge: gpt-oss-120b, A/B swap on all 36)

- Prefer-first rate: **0.25** (n = 36)
- Wilson 95% CI: [0.138, 0.411]
- Two-sided binomial p vs 0.5: **0.004 (significant)**

Unlike July (where position bias was not significant), gpt-oss-120b shows a
real, significant tendency to favor the *second*-listed answer. A position-bias
test earns its keep precisely because the answer differs by model — you cannot
assume it away.

### Confidence calibration (Brier)

| Model | Brier |
|---|---:|
| `gpt-oss-120b` | 0.232 |
| `gpt-oss-20b` | 0.240 |

Both are reasonable and similar — neither is the confidently-wrong outlier that
July's llama was (Brier 0.40).

### Verbosity

Spearman ρ between judge score and total candidate length = **−0.37** (p = 0.0015,
n = 72). A weak-to-moderate signal, not a strict paired verbosity-bias test;
retained as a caveat, not a headline.

## Deterministic anomaly detection (no LLM, no cost)

Unchanged across runs — it has no model dependency. 60 synthetic invoices, 9
injected anomalies (15%), rule pass scored set-based against injected labels:

| Category | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| duplicate | 2 | 0 | 0 | 1.000 | 1.000 | **1.000** |
| amount_outlier | 3 | 0 | 0 | 1.000 | 1.000 | **1.000** |
| off_cadence | 2 | 0 | 1 | 1.000 | 0.667 | 0.800 |
| missing_po | 1 | 3 | 0 | 0.250 | 1.000 | 0.400 |
| **micro** | 8 | 3 | 1 | 0.727 | 0.889 | **0.800** |
| **invoice-level flag** | 8 | 2 | 1 | 0.800 | 0.889 | **0.842** |

The two crisp rules are perfect; the `missing_po` false positives are vendors
near (not at) 100% historical PO rate — arguably worth surfacing in a real AP
workflow. Left as-is.

## LLM invoice extraction

50 invoices, `gpt-oss-120b`, 3 s per-call delay. Of the 50, **44 returned a
schema-valid `Invoice`** and 6 failed Pydantic-AI's output validation (the model
occasionally emits non-conforming JSON; those items are skipped, not scored).
On the 44 that returned:

- Mean field accuracy: **1.000** (all 9 fields correct on every returned invoice)
- Mean line-item F1: **1.000**

Note the **eval-strictness audit** that still stands from the original work: the
line-item eval once keyed identity on `str(unit_price)`, so `342.50` vs `342.5`
(numerically identical) were scored as mismatches, manufacturing a fake error.
Fixed by normalizing to `f"{float(x):.2f}"`. Auditing your own eval is the point.

## Reproducibility — record / replay

Every LLM call routes through a content-addressed cache
(`eval/llm_cache.py`, keyed on model + output-type + exact prompt). Downstream
metrics are seeded, so a replay reproduces the numbers above **exactly, offline,
with no API key and no cost**:

```bash
uv sync
uv run python -m eval.harness --replay        # reproduces this report from results/llm_cache.json
```

To refresh the cache against live models (billed, needs GROQ_API_KEY):

```bash
uv run python -m eval.harness --record
```

Deterministic legs need neither a key nor the cache:

```bash
uv run python scripts/generate_invoices.py
uv run python -m eval.harness --no-llm         # anomaly leg only
```

The shipped `results/llm_cache.json` (152 responses) is what makes the October
headline reproducible by anyone — the exact thing the July run lacked when its
model disappeared.

## Caveats

- **Model deprecation is the headline, not a footnote.** `llama-3.3-70b-versatile`
  was retired by Groq between the two runs; the original finding cannot be
  reproduced. This is why the cache exists.
- **Small gold set.** n = 36 (26 trivial + 10 subtle) yields usable κ CIs but is
  not publication-scale. A real study wants ≥ 100 items, ~1:1 trivial:subtle.
  With 10 subtle items, the accuracy intervals overlap: 80% vs 50% gives Wilson
  95% CIs of about [0.49, 0.94] and [0.24, 0.76] (July's 20% vs 70% overlaps
  too), so the reversal of the ranking is not statistically established.
- **Same-model drift.** `gpt-oss-20b` changed 5 of 36 verdicts between runs with
  an identical prompt at `temperature=0`. A judge needs several runs, not one,
  before its accuracy is reported.
- **Judges never see the records.** Items whose correct answer depends on the
  vendor store cannot be decided by a judge shown only the question and answers
  (see the item-level comparison).
- **Non-determinism.** Even at `temperature=0`, hosted LLMs are not perfectly
  deterministic; the cache freezes one run so the *analysis* is exactly
  reproducible even though a fresh `--record` may differ slightly.
- **Synthetic data.** Vendors, invoices, and anomalies are generated by
  `scripts/generate_invoices.py`. The reproducibility lesson transfers; the exact
  accuracies are dataset-specific.
- **Two judges, one provider.** A cross-provider judge (e.g. a Claude judge via
  Anthropic) would strengthen the "contingent across labs" point — the harness is
  provider-agnostic and ready for it.
- **6/50 extraction failures** are schema-validation retries, not extraction
  errors on returned invoices.

---

Original run: 2026-07-07 (llama-3.3-70b-versatile, since retired).
Reproduction + reframe: 2026-10-08 (gpt-oss-120b vs gpt-oss-20b).
