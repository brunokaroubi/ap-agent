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
