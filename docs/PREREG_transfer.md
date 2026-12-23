# Test plan fixed before running (23 Dec 2026)

**Already seen:** season-held-out scores on this wheat trial with and without per-flight normalisation, at the full plot mix.
**Not seen:** any single-rate or skewed-mix result, any reference-anchored result, any EnMAP model.

## Experiment 1: wheat, one season held out
- Dates and plots as in the published benchmark (their "part" dates, 17 flights, VNIR); 420-950 nm in 10 nm bins, log reflectance, whole-plot means.
  Predictions are averaged over a season's flights per plot, as they do. Ridge; alpha picked by leaving out one *training* season.
- **Target field:** "mixed" (all rates) or a farm-like field at ONE fertiliser rate (100, 200 or 350). Single-rate score = RMSE pooled over the three fields.
- **Scaling of the new field:** A none (training statistics); B published (one scalar per flight, then per band over the season);
  C per flight and band; D half-way between A and C; G as C, with training also cut into single-rate fields;
  **E reference-anchored**: per flight and band, using only 12 reference plots (4 per rate, unlabelled apart from rate), in training and in the new season.
- 20 random reference draws. Reference plots are never scored, for any method. Also shown: mean predictor, fertiliser lookup,
  A plus an offset from the harvest labels of the same 12 plots (F), and E with 3, 6, 24 plots.
- Primary target nitrogen uptake; secondary grain yield.
- **H1 (hidden failure):** C is at least 20% worse on single-rate than on mixed, in all 3 seasons.
- **H2 (fix):** E beats the best of A, B, C, D, G on single-rate fields in all 3 seasons, by at least 15% on average.
- **H3 (useful):** E beats the fertiliser lookup in at least 2 of 3 seasons.

## Experiment 2: independent check, EnMAP satellite, Czechia
- Field-mean spectra from similar dates: 2023 (days 171, 176) against 2024 (day 169), both directions. Crop groups with at least 10 fields in each year.
- Logistic regression on log reflectance; C picked by field-grouped CV in the training year. Metric: balanced accuracy over all scored fields.
- Statistics for the new scene come from 100 fields: natural mix, or 80% one crop (each crop in turn). 20 draws. Methods A, C, D, and
  **E: 3 known fields per crop**. Also shown: the same known fields simply added to training (F).
- **H1b:** C loses at least 5 points when skewed, in both directions. **H2b:** E beats the best of A, C, D when skewed, by at least 3 points in both directions.

A failed hypothesis is reported as failed. Anything added later is labelled exploratory.
