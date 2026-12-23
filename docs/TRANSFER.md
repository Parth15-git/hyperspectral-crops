# Does scaling a new flight by its own spectra really transfer?

The plan and pass marks were fixed first ([PREREG_transfer.md](PREREG_transfer.md)); related work is in [GAPS.md](../GAPS.md).

![Result](../results/figure_transfer.png)

**Short answer.** Scaling a new drone flight by its own spectra looks like a fix for season change. For nitrogen that is partly an artefact
of trial design: every season had the same mix of fertiliser rates. With one rate per field, as on a real farm, error rose 16%, 43% and 82%
in the three held-out seasons. Twelve reference plots repaired it in two of three. The satellite check did not support either idea.
**None of the pre-set success rules for the failure and the fix was fully met.**

## Pre-set hypotheses

| | Rule | Result | Verdict |
|---|---|---|---|
| H1 | Self-scaling at least 20% worse with one rate per field, all 3 seasons (nitrogen) | +16%, +43%, +82% | **Not met** (2 of 3) |
| H2 | 12 reference plots beat every other scaling in all 3 seasons, by 15% on average | 2% worse, 22% better, 40% better | **Not met** (2 of 3; average 20% better) |
| H3 | Beats the fertiliser lookup in at least 2 of 3 seasons | 47.9 v 50.6; 33.9 v 32.8; 31.77 v 31.83 | Met on paper only: one win is 0.06 kg/ha |
| H1b | Satellite: skewed crop mix costs 5+ points, both directions | 1.8 and 2.2 points | **Not met** |
| H2b | Satellite: reference fields beat the others by 3+ points | 3.7 and 5.1 points *worse* than the best | **Not met** |

## Wheat, season held out: RMSE

| Method | N uptake, mixed: 2021 / 22 / 23 | N uptake, one rate per field | Yield (t/ha), mixed | Yield, one rate per field |
|---|---|---|---|---|
| Guess the training average | 64 / 50 / 54 | same | 2.50 / 2.43 / 1.34 | same |
| Fertiliser lookup | 51 / 33 / 32 | same | 2.50 / 2.42 / 1.34 | same |
| A no scaling | 53 / 65 / 57 | same | 2.35 / 2.38 / 2.06 | same |
| B scaling as in the published code | 51 / 32 / 35 | 58 / 43 / 53 | 2.20 / 2.09 / 1.42 | 2.19 / 2.09 / 1.14 |
| C each flight by itself | 48 / 31 / 32 | 56 / 45 / 57 | 1.79 / 1.63 / 1.53 | 1.79 / 1.65 / 1.13 |
| E 12 reference plots | 48 / 34 / 32 | same | 1.93 / 1.93 / 1.59 | same |

- **Yield did not break.** A likely reason is that yield hardly depends on fertiliser rate here (the lookup is no better than the average), so removing the
  rate signal costs little. This suggests the risk arises when the target varies along whatever is removed by scaling. That is an interpretation, not a tested claim.
- **Published baseline re-run:** the authors' ridge settings on their sub-plot spectra gave 1.82 / 1.98 / 1.58 t/ha, inside their reported 1.26-2.54 range
  for all models. Their per-model figures were not accessible, so exact agreement is unconfirmed.
- Against that re-run, C is slightly better in all three seasons (1.79 / 1.63 / 1.53). It uses fewer bands, whole-plot means and a tuned ridge strength,
  and leaves out 24 reference plots, so this is **not** a like-for-like win and we do not claim one.

## EnMAP satellite, Czechia, balanced accuracy over 10 crops

| Method | 2023 to 2024 | 2024 to 2023 |
|---|---|---|
| Same-year cross-validation | 0.53 | 0.64 |
| A no scaling | 0.31 | 0.25 |
| C scene by itself, natural / skewed mix | 0.28 / 0.26 | 0.22 / 0.20 |
| D half-way, natural / skewed | 0.32 / 0.31 | 0.25 / 0.25 |
| E scaled by 3 known fields per crop | 0.27 | 0.20 |
| F the same known fields added to training | **0.41** | **0.42** |

A crop map trained in one year loses about 40-60% of its accuracy in the next, and no scaling repaired it.

## Exploratory controls (added afterwards)
A few local *labels* helped more than any scaling, and the old model added something beyond the labels:
- Satellite, 3 fields per crop: new labels alone 0.30 / 0.37; old year plus new labels 0.41 / 0.41.
- Nitrogen, 12 harvest labels: old model plus labels 51 / 28 / 21; fertiliser lookup plus the same labels 49 / 34 / 23. Harvest labels arrive too late to guide that season's fertiliser.

## Limits
- One wheat trial with three seasons: three test cases, not enough for a general rule.
- "Single-rate fields" are subsets of trial plots, not real farm fields.
- The EnMAP crop labels are grouped by the data authors and field spectra were averaged by us; two or three scenes only.
- The new-season wheat data had already been used in the baseline work, so only the mix and reference tests were unseen.
- "Not found before" refers only to the searches in GAPS.md, which mostly saw abstracts.
