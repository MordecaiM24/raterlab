# RaterLab

**When does inter-model agreement overstate reliability?**

Teams increasingly replace human annotation pools with LLM ensembles, and the
standard argument is "the models agree with each other, so they're reliable."
RaterLab measures when that argument fails: do LLM raters make *correlated*
errors that inflate Krippendorff's alpha in ways human rater pools don't — and
can you detect it without gold labels?

<!-- FINDING:BEGIN -->
**Finding (full grid, 9 LLM raters × 8 attributes, 5,535 ratings):** on implicit-judgment
annotation (emotional support), the LLM ensemble agrees with itself *more* than trained
humans do (model–model α = 0.73 [0.59, 0.83] vs human–human α = 0.52 [0.32, 0.69]) while
tracking humans *worse* than humans track each other (human–model α = 0.43 [0.21, 0.61]);
pooled over gold-labeled attributes, 51% of ensemble errors are systematic (the majority
shares the same wrong label), and persona diversity buys almost no rater diversity —
same-model rater pairs agree more than same-persona pairs on 8/8 attributes. Ensemble
agreement is a valid QA signal on explicit attributes (sentiment, perspective) and an
actively misleading one on implicit or context-starved attributes. Details: [NOTE.md](NOTE.md).
<!-- FINDING:END -->

![Forest plot](runs/main/forest.png)

## What it does

- Runs a **rater grid** — every rater is a (model, persona) cell — over six
  human-annotated content-analysis datasets (emotional support, brand topics,
  dialogue codes, cancer narratives, discrete emotions, sentiment), using the
  same codebooks the human annotators saw.
- Computes the **3×3 reliability comparison** per attribute: human–human,
  model–model, and human–model Krippendorff's alpha (nominal, ordinal, and
  MASI for multi-label), each with item-level bootstrap CIs.
- **Decomposes errors** where gold labels exist into systematic (the pool is
  wrong the same way) vs idiosyncratic, and measures **herding**: model–model
  agreement conditioned on the model majority being wrong.
- **Axis dominance**: does varying the model family move labels more than
  varying the persona? (If so, "N personas of one model" is closer to 1 rater
  than N.)
- Clusters the worst disagreement items into hand-labelable failure modes.

## Install & reproduce (no API keys needed)

```bash
pip install -e .
raterlab report runs/main        # recomputes stats + forest plot from committed ratings
pytest                           # includes validation of alpha against reference implementations
```

Every model response is committed (`runs/main/traces.jsonl`, cache in
`runs/main/cache/`), so the full analysis reproduces offline in minutes.

## Re-run the experiment

```bash
raterlab run configs/grid.yaml   # needs the codex / cursor-agent / claude CLIs
raterlab report runs/main
```

Model calls go through `raterlab/llmgate` — a vendored-friendly wrapper with a
disk cache keyed on the request hash, retries, a JSONL trace log, and a token
meter. Swapping the rater pool (e.g. to Command R+, a Claude size sweep, or an
open-model pool on Together) is a config change.

## Statistics

`raterlab.stats` implements Krippendorff's alpha in the coincidence-matrix
formulation with pluggable distances (nominal, ordinal, interval, MASI for
label sets), arbitrary rater subsets, missing data, item-level bootstrap CIs,
a cross-group alpha for the human–model cell, pairwise agreement matrices,
and the systematic/idiosyncratic error decomposition. It is validated in
`tests/test_stats.py` against the `krippendorff` reference package, NLTK's
`AnnotationTask`, and a fully hand-computed example.

## Data

`data/` holds six datasets from published content-analysis work (text +
human annotator labels + codebooks). Three have multiple annotators (the
human–human baseline); three have adjudicated gold labels. Texts remain in
their original research context; see each `codebook.txt`.

## Limitations

- The CLI backends expose no sampling temperature, so the planned temperature
  axis collapsed into the persona axis; rater = (model, persona).
- For gold-only datasets the "human" side of human–model alpha is a single
  adjudicated label, not a rater pool (marked * in the figure).
- Model raters run through coding-agent CLI harnesses (codex / cursor-agent /
  claude), which add their own system prompts around the rubric.
