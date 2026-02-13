# RaterLab run report

## 3×3 reliability comparison

| attribute | level | n | human–human | model–model | human–model |
|---|---|---|---|---|---|
| CES.ES | ordinal | 39 | 0.52 [0.32, 0.69] | 0.73 [0.59, 0.83] | 0.43 [0.21, 0.61] |
| BCD.PT | nominal | 44 | 0.82 [0.70, 0.94] | 0.73 [0.64, 0.80] | 0.52 [0.36, 0.65] |
| BCD.D | multilabel | 92 | 0.68 [0.60, 0.75] | 0.53 [0.47, 0.59] | -0.23 [-0.37, -0.13] |
| CN.NES | multilabel | 60 | 0.75 [0.66, 0.83] | 0.76 [0.70, 0.82] | 0.39 [0.30, 0.47] |
| CN.NP | nominal | 60 | 0.81 [0.68, 0.93] | 0.62 [0.48, 0.74] | 0.60 [0.48, 0.70] |
| EXP.SENT \* | ordinal | 20 | — | 0.84 [0.67, 0.96] | 0.53 [0.06, 0.86] |
| FWPE.EMO \* | multilabel | 100 | — | 0.59 [0.54, 0.63] | 0.39 [0.31, 0.46] |
| PIS.SENT \* | nominal | 200 | — | 0.89 [0.84, 0.93] | 0.77 [0.68, 0.84] |

\* human side is a single gold/consensus label, not a rater pool.

## Herding: model–model agreement when the model majority is wrong

| attribute | n right | n wrong | α when right | α when wrong |
|---|---|---|---|---|
| CN.NES | 23 | 33 | 0.74 [0.63, 0.83] | 0.79 [0.72, 0.86] |
| CN.NP | 52 | 6 | 0.73 [0.56, 0.84] | 0.15 [-0.10, 0.29] |
| EXP.SENT | 15 | 5 | 0.86 [0.66, 0.98] | 0.63 [-0.04, 1.00] |
| FWPE.EMO | 33 | 43 | 0.71 [0.63, 0.79] | 0.64 [0.57, 0.69] |
| PIS.SENT | 179 | 21 | 0.93 [0.89, 0.96] | 0.53 [0.26, 0.71] |

## Axis dominance: what moves labels more, model or persona?

| attribute | same model, diff persona | same persona, diff model | diff both |
|---|---|---|---|
| CES.ES | 0.963 | 0.929 | 0.929 |
| BCD.PT | 0.866 | 0.747 | 0.755 |
| BCD.D | 0.804 | 0.685 | 0.677 |
| CN.NES | 0.887 | 0.799 | 0.795 |
| CN.NP | 0.878 | 0.820 | 0.813 |
| EXP.SENT | 0.967 | 0.940 | 0.938 |
| FWPE.EMO | 0.768 | 0.598 | 0.592 |
| PIS.SENT | 0.969 | 0.937 | 0.938 |

## Error decomposition vs gold (model pool)

| attribute | all correct | systematic | idiosyncratic | split | shared-error rate |
|---|---|---|---|---|---|
| CN.NES | 9 | 33 | 14 | 4 | 0.65 |
| CN.NP | 35 | 6 | 17 | 2 | 0.24 |
| EXP.SENT | 11 | 5 | 4 | 0 | 0.56 |
| FWPE.EMO | 11 | 43 | 22 | 24 | 0.48 |
| PIS.SENT | 163 | 21 | 16 | 0 | 0.57 |

## Disagreement clusters

### Cluster 3 (n=43) — terms: post, make, like, note, business, free
- `CES.ES` CES-028 (split=0.0, vs-human=1.0): Fly free beautiful lady üòò…
- `BCD.PT` BCD-021 (split=0.0, vs-human=1.0): Post: You made it through the week, now celebrate with a sweet treat!…
- `BCD.PT` BCD-060 (split=0.389, vs-human=1.0): Post: Find the perfect intersection between your brand and your influencer‚Äôs content .…

### Cluster 0 (n=26) — terms: flintwatercrisis, flint, water, crisis, com, children
- `BCD.PT` BCD-065 (split=0.389, vs-human=1.0): Comment: Check out the Ne√Øcy store here: https://www.neicyshop.com/…
- `FWPE.EMO` FWPE-012 (split=0.321, vs-human=1.0): @LittleMissFlint HAPPY BIRTHDAY, SWEETIE! You are an inspiration to millions. And you never let us forget! #FlintWaterCrisis #FlintWater…
- `FWPE.EMO` FWPE-026 (split=0.37, vs-human=1.0): our babies  in flint deserve better. They deserve love. #flintstone #flintproud #FlintWaterCrisis…

### Cluster 2 (n=24) — terms: avon, comment, color, use, shop, love
- `BCD.D` BCD-000 (split=0.598, vs-human=1.0): Post: No more fake eyelashes, period. After 8 weeks of using our Anew Clinical Unlimited Lashes serum, 84% of women agreed that lashes looked LONGER & FULLER.üò≤  Shop Avon Unlimi…
- `BCD.D` BCD-001 (split=0.0, vs-human=1.0): Comment: There are other products that are made for your eyelashes but they are known to change the color of your pupils. Does this product do the same or does anyone know…
- `BCD.D` BCD-004 (split=0.0, vs-human=1.0): Comment: What did you use for brows?…

### Cluster 4 (n=24) — terms: comment, available, shopify, share, ones, hi
- `BCD.D` BCD-008 (split=0.0, vs-human=1.0): Comment: Love the sparkles in the eyeshadow! Beautiful! üòç…
- `BCD.D` BCD-010 (split=0.0, vs-human=1.0): Comment: Brows?…
- `BCD.D` BCD-013 (split=0.0, vs-human=1.0): Comment: What colors are the browner ones??…

### Cluster 1 (n=7) — terms: cancer, breast, http, metastatic, powerful, opens
- `CES.ES` CES-038 (split=0.556, vs-human=1.0): Next Tuesday i am having a mastectomy for grade 3 breast cancer...no reconstruction.  ... absolutely terrified....bu  t i have no choice.... SO LETS DO THIS üíñüíñ…
- `CN.NES` CN-023 (split=0.0, vs-human=1.0): It's #unacceptable that Olivia Newton-John and so many others are living with metastatic breast cancer. Watch as she opens up about her reality in such a positive way on CBS Sunday…
- `CN.NES` CN-033 (split=0.0, vs-human=1.0): When breast cancer became personal, Julie was driven to create her very own “Biggest Pink Breakfast” event – and grow it every year. This October, it became her biggest backyard ev…

### Cluster 5 (n=5) — terms: live, comment, craving, biggest, product, help
- `BCD.D` BCD-025 (split=0.0, vs-human=1.0): Comment: But I live in Australia…
- `BCD.D` BCD-033 (split=0.0, vs-human=1.0): Comment: i live in zip code 75089 can someone in this zip code help me sign up?…
- `BCD.D` BCD-040 (split=0.0, vs-human=1.0): Comment: The biggest craving is Avon. No one where I live sells anymore…


## Coverage

| attribute | raters | ratings obtained / expected |
|---|---|---|
| CES.ES | 9 | 351 / 351 |
| BCD.PT | 9 | 396 / 396 |
| BCD.D | 9 | 828 / 828 |
| CN.NES | 9 | 540 / 540 |
| CN.NP | 9 | 540 / 540 |
| EXP.SENT | 9 | 180 / 180 |
| FWPE.EMO | 9 | 900 / 900 |
| PIS.SENT | 9 | 1800 / 1800 |
