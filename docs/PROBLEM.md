# Problem statement (fixed before any model was trained)

Written 23 Dec 2026, after looking at labels and file formats but before any model result.

**Real question.** Given one hyperspectral image, can we tell (A) which crop grows in a field and
(B) how well-fed that crop is, *for fields or seasons the model has never seen*?
This mirrors STAR.VISION Track 3: "map agricultural areas and assess relative crop health".

## Task A: crop mapping from a satellite
- **Data:** HyDACI6, PRISMA L2C, 30 m, 187 bands, Brasov (Romania), 2024.
- **Input:** spectrum of one pixel on **14 May 2024** (the date the label mask was drawn on, so the primary date).
  The other five dates are secondary and exploratory.
- **Output:** crop class. Only classes with at least 3 separate fields of >=10 pixels are used
  (winter wheat, spring wheat, corn, sugar beet, permanent grassland, winter rapeseed), so that each class can be
  in both training and test. A "field" is a connected patch of one label.
- **Primary metric:** macro-F1 (every crop counts equally). Secondary: pixel accuracy, field-level majority-vote accuracy.
- **Splits:** 3-fold. *Random pixel* (the usual, leaky way) against *field-held-out*
  (whole fields held out, and training pixels within 3 pixels / 90 m of a test field dropped). 5 repeats each.
  **Headline = field-held-out.**

## Task B: crop health (nitrogen status) from plot spectra
- **Data:** winter-wheat nitrogen trial, UAV VNIR+SWIR plot means, 2021-2023, 360 plots per season (Mellor et al. 2026).
- **Input:** one plot spectrum on one flight between 14 May and 30 June, averaged to 10 nm bands (satellite-like).
- **Output (primary):** total above-ground nitrogen uptake at harvest, kg N/ha. This is a measured
  indicator of how well-fed the crop was. **Secondary output:** grain yield, t/ha.
- **Primary metric:** RMSE; also R2 on pooled held-out predictions.
- **Splits:** *random row* (same plot on another date may be in training), *plot-held-out*,
  *block-held-out* (season x replicate block), *season-held-out*. **Headline = season-held-out**, since
  a useful model must work next year.
- **Non-spectral reference:** a lookup of mean uptake by fertiliser rate. A spectral model that cannot beat it
  adds little when the farm's fertiliser record is known.

## Models, fixed in advance
1. Mean predictor / majority class. 2. Vegetation indices + ridge / logistic regression.
3. PLS (regression or discriminant), components chosen inside the training folds only.
4. Gradient-boosted trees. 5. Small 1D CNN on the CPU, early stopping on groups held out from the training folds.

PLS and the CNN see SNV-normalised spectra (removes brightness differences); indices and trees see reflectance.

## Wavelength importance
Measured on held-out data under the headline split: shuffle one spectral region and record the loss in score;
then retrain PLS with one region only. Shuffling alone understates regions that carry duplicate information.

## Not claimed
- "Health" is nitrogen status and yield, not disease. No soil property is predicted (see README, data choices).
- The satellite scene has no health labels, so any health map made from it is a relative index, not validated.

## Data-quality amendments (made before any model result)
- Wheat SWIR above 1960 nm is dead (zeros) or wild on three of the four 2021 flights, so Task B uses 420-1340 and 1450-1800 nm.
- Flight 210608 is dropped: its SWIR values are about 1000 times too small. Flight 210624 has no SWIR file.
- A plot-date is dropped if any kept 10 nm band is <=0 or >1.2 reflectance.

## Deviations made after seeing results
- Season-held-out spectral models scored worse than the mean predictor, so wavelength importance measured there is not
  meaningful. It is reported for block-held-out instead (`src/wheat_bands.py`).
- `src/wheat_transfer.py` (per-flight normalisation, ranking within a flight) was added as an exploratory check of that failure.
