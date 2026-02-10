# RaterLab — Reliability Decomposition for LLM Annotator Ensembles

**Targets:** Cohere ML Intern (primary), Anthropic Fellows, Together, general AI-lab
outreach. Feeds the Wong multi-agent content-analysis research line directly.

## The question it answers

Teams want to replace human annotation with LLM ensembles. The standard move is
"models agree with each other, therefore they're reliable." RaterLab asks: **when
does inter-model agreement overstate reliability?** — i.e., do LLM raters make
*correlated* errors that inflate Krippendorff's alpha in ways human rater pools
don't, and can you detect it without gold labels?

This is your paper's question, productized. That's the pitch: "I do this research
academically; here's the tool version running on your models."

## Candidate headline findings (hunt for one, report honestly)

1. **Herding:** model–model alpha > human–human alpha on the same items, *including*
   on items where models are wrong — diverse-looking ensembles share failure modes,
   so ensemble agreement is a biased reliability estimator.
2. **Axis dominance:** varying model family changes labels far more than varying
   persona/temperature (or the reverse) — i.e., the common "N personas of one model"
   ensemble is closer to 1 rater than N.
3. **Attribute split:** models are human-level reliable on explicit attributes
   (topic, stance) and diverge sharply on implicit ones (sarcasm, harm severity) —
   where human disagreement itself carries signal.

If the data refuses to show any of them, the null result with tight CIs is still a note
("LLM ensemble agreement tracked human agreement surprisingly well on X") — report
what you find.

## Design

**Rater = (model, prompt persona, temperature).** Grid:
- Models: 3–4 families — Command R+ (Cohere skin), Claude Sonnet, GPT, one open
  model (Llama/Qwen via Together). Base build can use whatever credits are cheap;
  re-skins re-run the grid on the target's models.
- Personas: 2–3 (neutral coder, sociologist framing, terse) with identical rubrics.
- Temperature: 0 and 0.7.
- Every rater sees the same rubric text the human annotators saw, lightly adapted.

**Statistics module (`raterlab.stats`):**
- Krippendorff's alpha (nominal + ordinal), computed for arbitrary rater subsets.
- Item-level bootstrap CIs (≥1k resamples) on every alpha reported.
- The 3×3 comparison that carries the paper: human–human, model–model, human–model
  alpha, per dataset and per attribute.
- Error decomposition where gold exists: systematic (shared bias direction) vs
  idiosyncratic disagreement; pairwise rater-agreement matrix.

**Disagreement clustering (`raterlab.clusters`):**
- Embed items where the model pool splits or diverges from humans; cluster
  (HDBSCAN or k-means, don't over-engineer); hand-label clusters ("sarcastic
  praise," "reclaimed slurs," …); 3 exemplars each in the report.

## Deliverables

- `raterlab` — pip-installable package + CLI: `raterlab run config.yaml`,
  `raterlab report runs/`. Includes `llmgate/` (client wrapper: disk cache keyed on
  request hash, retry, cost meter, JSONL trace log) — **written to be vendored into
  MemBench afterward**.
- **The chart:** forest plot of alphas with CIs — human–human vs model–model vs
  human–model, grouped by attribute. One figure, tells the whole story.
- Two-page technical note (finding → method → the chart → error analysis → "what
  I'd distrust").
- Traces published in-repo so anyone can recompute stats without API keys.

## Phases

| Phase | Work | Hours |
|-------|------|-------|
| 1 | Data acquisition, sampling, rubric adaptation, human-baseline alphas computed (sanity: reproduce published values) | 4–6 |
| 2 | `llmgate` + rater harness; full grid run on primary dataset | 6–8 |
| 3 | Stats module: alpha, bootstrap CIs, 3×3 comparison, decomposition | 6–8 |
| 4 | Disagreement clustering + hand-labeling | 4–6 |
| 5 | Chart, technical note, README rewrite around the finding | 6–8 |
| 6 | Packaging polish, reproduce-from-traces path, second dataset robustness run | 4–6 |

Cut order if over budget: drop secondary dataset → drop clustering → never drop CIs
or the error-analysis section.

## Re-skins (2–3h each)

- **Cohere:** re-run grid with Command R+/Command R as the rater pool; note
  addressed to model-quality/evals folks; mention Cohere models' rank in the
  agreement matrix (whatever it is — honestly).
- **Anthropic:** DICES is safety data — frame as "reliability of model-based safety
  annotation," run Claude family across sizes as the model axis.
- **Together:** open-model rater pool served via Together API; angle: "evaluation
  infrastructure for open models."

## Risks

- **Alpha implementation bugs are embarrassing** — validate against `krippendorff`
  pip package and one hand-computed toy example before trusting anything.
- **Dataset licensing:** DICES and GoEmotions are research-friendly; keep
  redistribution to derived traces if terms are unclear.
- **Finding doesn't materialize:** the 3×3 comparison is publishable-shape output
  regardless of which way it points. Do not torture the data; the audience is
  professional statisticians of exactly this kind of claim.

## Definition of done

A stranger can `pip install`, re-run the headline experiment from cached traces in
<5 minutes, see the forest plot, and read a note whose first sentence states a
quantified finding with a CI. The Wong-lab codebase gains the stats module.
