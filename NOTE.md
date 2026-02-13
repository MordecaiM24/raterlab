# When inter-model agreement overstates reliability

**Finding.** On the one attribute in our data where label assignment requires reading
social nuance rather than applying explicit rules — 3-point emotional-support coding of
cancer-support comments — a 9-rater LLM ensemble agreed with itself substantially more
than trained human annotators did (model–model Krippendorff's α = 0.73 [0.59, 0.83] vs
human–human α = 0.52 [0.32, 0.69]), while agreeing with those humans *less* than the
humans agreed with each other (human–model α = 0.43 [0.21, 0.61]). Pooled across the
five attributes with gold labels, when the model-ensemble majority erred, 51% of the
time the majority shared the *same wrong label* (108/211 error items) — so ensemble
consensus is not evidence of validity: the majority label was simply wrong on 26% of
gold-labeled items, most often unanimously wrong, with no agreement-based signal
distinguishing those items on the hardest attributes.

## Method

**Raters.** 9 LLM raters = 3 model families (GPT-5.5, Composer-2.5, Sonnet) × 3
personas (neutral coder, sociologist framing, terse), each given the same codebook text
the human annotators used, lightly adapted (output-format instructions only). The
planned temperature axis was dropped: the CLI backends used expose no sampling
temperature; rater = (model, persona). Models rated 615 item-attribute pairs each
(5,535 ratings, 100% coverage), batched 10 items per call.

**Data.** Six published content-analysis datasets: three with multiple trained human
annotators (emotional support, 1–3 ordinal; brand-post primary topic, 10-class nominal;
dialogue codes, multi-label ×7) and three with adjudicated gold labels only (narrative
events multi-label ×5 + narrator perspective with both annotators *and* gold;
discrete emotions multi-label ×13; sentiment ×2 datasets).

**Statistics.** Krippendorff's α in the coincidence-matrix formulation — nominal,
ordinal, and MASI (Passonneau 2006) distance for multi-label sets — with 95% CIs from
1,000-resample item-level bootstrap. Implementation validated against the
`krippendorff` reference package (to 1e-10, incl. missing data), NLTK's
`AnnotationTask`, and a hand-computed example. The human–model cell uses a cross-group
α: observed disagreement over cross-group pairs only, expected disagreement from the
combined pool (reduces exactly to standard 2-rater α when each side has one rater).
For gold-only datasets the "human" side is the single adjudicated label (marked \*).

## The chart

![Forest plot](runs/main/forest.png)

Three consistent patterns:

1. **Human–model agreement is the floor, everywhere.** On all five attributes with a
   human pool, the human–model α is at or below both within-group αs. Models are not
   "extra annotators drawn from the human distribution"; they are a distinct
   population whose consensus sits measurably away from the human one.
2. **The gap is small where rules are explicit, large where they aren't.** Sentiment
   (α_HM = 0.77 [0.68, 0.84]) and narrator perspective (0.60) survive; emotional
   support (0.43), narrative events (0.39), emotions (0.39) do not — and on emotional
   support, models *look* more reliable than humans (0.73 vs 0.52) exactly where they
   track humans worst.
3. **Multi-label attributes fare worst** — the three lowest human–model cells are the
   three MASI attributes.

## Error analysis

**Herding is attribute-dependent.** Conditioning model–model α on whether the model
majority matched gold: on easy explicit tasks, internal disagreement does flag error
(sentiment: α = 0.93 when right vs 0.53 when wrong; perspective: 0.73 vs 0.15) — there,
low ensemble agreement is a usable error detector. But on narrative-event coding the
signal *inverts*: α = 0.79 [0.72, 0.86] on wrong-majority items vs 0.74 [0.63, 0.83] on
right ones. The ensemble was most confident precisely where it was wrong (33/56
gold-labeled items had a wrong majority; 65% of errors systematic). Agreement-as-QA
works only where you need it least.

**The persona axis is cosmetic.** Same-model/different-persona rater pairs agree more
than different-model/same-persona pairs on **all 8 attributes** (mean gap +0.08 in
pairwise agreement; largest on the subjective attributes, e.g. +0.17 on emotions).
Prompt-persona diversity does not buy rater diversity: an "ensemble" of N personas of
one model is closer to 1 rater than to N. Ensemble claims should count model families,
not prompts.

**Silent failure under missing context (BCD dialogue codes, α_HM = −0.23).** 55 of 92
dialogue-code items are bare customer comments; the human coders labeled the
*organization's replies* to those comments from thread context that is not in the
dataset text. The models — structurally blind to what they were being asked about —
still produced internally consistent labels (α_MM = 0.53 [0.47, 0.59]) and never
signaled the input was insufficient: they mostly coded the comment itself, yielding
below-chance agreement with humans. We report this as an information-asymmetry
artifact, not model failure — but that is the point: **within-ensemble agreement
carried zero information about label validity.** A team validating this pipeline by
inter-model agreement alone would have shipped labels anti-correlated with truth.

**Disagreement clusters** (TF-IDF + k-means over the top-scoring disagreement items,
hand-labeled from exemplars; `runs/main/clusters.json`):

- *Unanimous-but-wrong on borderline intensity* (n=43): short warm texts ("Fly free
  beautiful lady 😘") where 2-vs-3 support or positive-vs-neutral is a calibration
  call; models pick one level unanimously, humans picked another.
- *Missing-context dialogue coding* (n=53 across three clusters): the BCD comment
  items above.
- *Mixed-emotion advocacy tweets* (n=26): grief + celebration + advocacy in one tweet
  (Flint water crisis birthday wishes); humans picked one dominant emotion, models
  scattered or over-set.
- *Narrative-scope boundary cases* (n=7): is "living with metastatic cancer"
  treatment, survivorship, or both?

## What I'd distrust

- **Our own headline cell.** CES has n=39 items and 4 human annotators; the
  MM−HH contrast's CIs overlap ([0.59, 0.83] vs [0.32, 0.69]). Directionally consistent
  with the pooled herding evidence, but a preregistered replication on a larger
  implicit-attribute dataset is the obvious next step.
- **Cross-α comparability.** The human–model cell uses a combined-pool chance baseline;
  it is exactly 2-rater α in the 1-vs-1 case but is not identical to the pooled α used
  for the within-group cells. Rank conclusions are robust to this; third-decimal
  comparisons are not.
- **Harness confound.** Raters run inside coding-agent CLIs (codex / cursor-agent /
  claude) that wrap the rubric in their own system prompts, and no temperature control
  was available. Persona effects could be even smaller against a clean API.
- **Gold labels aren't ground truth.** On gold-only datasets, "wrong" means "differs
  from one adjudicated label" — some "systematic model errors" may be defensible
  readings. That is precisely why the multi-annotator datasets, where human
  disagreement is observable, are the ones to trust — and they show the same pattern.

## Reproduce

```bash
pip install -e . && raterlab report runs/main   # offline, from committed traces, <1 min
```
