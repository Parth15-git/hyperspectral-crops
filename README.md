# Crop mapping and crop health from hyperspectral spectra: first baseline

Two questions, both tested on fields or seasons the model has never seen:
**A.** which crop is this (satellite)? **B.** how much nitrogen did this wheat take up (drone)?
The problem statement, metrics and splits were fixed first: [docs/PROBLEM.md](docs/PROBLEM.md), with later deviations listed at its end.

![Results](results/figure.png)

## Results

### A. Crop map, PRISMA satellite, 14 May 2024 (6 crops, 31 fields, 5,136 pixels)
Macro-F1, mean of 5 random fold draws; range in brackets.

| Model | Random pixels (leaky) | **Whole fields held out** | Fields right by majority vote |
|---|---|---|---|
| Majority class | 0.07 | 0.08 | 23% |
| Vegetation indices + logistic regression | 0.90 | 0.69 (0.66-0.74) | 75% |
| **PLS-DA** | 0.99 | **0.86 (0.77-0.89)** | 92% |
| Boosted trees | 0.99 | 0.64 (0.60-0.69) | 79% |
| 1D CNN | 0.99 | 0.68 (0.57-0.76) | 81% |

Random-pixel testing makes three models look equal at 0.99. On new fields they are far apart.
The main confusion is corn against sugar beet. In mid-May both are probably mostly bare soil; that is our reading, not checked.
Other dates (exploratory, 3 draws, PLS-DA): 23 Mar 0.72, 14 May 0.85, **18 Jun 0.89**, 30 Jun 0.61, 11 Jul 0.67, 18 Oct 0.50, all six stacked **0.94**.

### B. Wheat nitrogen uptake, drone spectra at 10 nm (5,274 plot-flights, 3 seasons)
RMSE in kg N/ha, with R2 in brackets. CNN values are the mean of 3 seeds.

| Model | Random rows | Plots held out | Field blocks held out | **New season** | New season, flight-normalised (exploratory) |
|---|---|---|---|---|---|
| Mean predictor | 52.5 (0.00) | 52.6 | 52.9 | **55.0 (-0.10)** | - |
| Fertiliser-rate lookup (not spectral) | 31.5 (0.64) | 31.5 | 32.3 | **36.1 (0.53)** | - |
| Indices + ridge | 42.0 (0.36) | 42.1 | 44.6 | 75.9 (-1.09) | 36.9 (0.51) |
| PLS | 26.5 (0.75) | 26.6 | 30.3 | 64.3 (-0.50) | 36.1 (0.53) |
| Boosted trees | 29.7 (0.68) | 29.8 | 33.6 | 70.3 (-0.79) | 40.9 (0.39) |
| 1D CNN | **20.2 (0.85)** | 20.5 | 25.0 (0.77) | 72.9 (-0.93) | 35.9 (0.53) |

- **As built, no spectral model works on a new season.** All are worse than guessing the average.
- Normalising each flight against itself, with no labels from the new season, removes most of that failure, but it then only matches the
  fertiliser lookup, and the follow-up below shows it depends on the plot mix. The benchmark's own code already uses a related scaling, so the idea is not new.
- *Ranking* plots within a flight does transfer. Mean Spearman correlation: normalised PLS 0.86, CNN 0.84. But the
  plain red-edge index NDRE, with no training, already gets 0.81, and so does the fertiliser rate.
- Repeat flights of the same plot did not inflate scores here (random rows and held-out plots are about equal). The large gap is between seasons.

Grain yield is harder. In a new season every spectral model is worse than the mean predictor (RMSE 1.92 t/ha; best is PLS, 2.30).
With flight normalisation the best are PLS 1.65 and CNN 1.67 (R2 about 0.15). Within-season R2 reached 0.66 (CNN, blocks held out).

### Which wavelengths matter
- **Nitrogen:** shuffling the **red edge (690-760 nm)** hurts all three models tested most (+33 to +61 kg/ha RMSE). As the only input,
  760-1000 nm (36), green 500-600 nm (37) and red edge (39) do best. **420-950 nm alone (28.8) is no worse than all
  bands (30.3)**, so a cheaper visible/near-infrared camera may be enough.
- **Crop type:** no single region is enough (best 0.55, against 0.86 for all bands). 420-1000 nm alone gives 0.78 and 1000-2450 nm
  alone 0.67, so here the shortwave infrared does add value.
- **Yield:** 950-1800 nm alone (1.38 t/ha) does slightly better than 420-950 nm alone (1.44); all bands give 1.23.
- Measured with fields (A) or field blocks (B) held out. New-season models fail, so their importances mean nothing and are not used.

### Follow-up: does flight normalisation really transfer?
Partly not. For nitrogen, its success above relies on every season having the same fertiliser mix. With one rate per field, error rose 16%, 43% and 82%.
Twelve reference plots repaired two of three seasons, and an independent satellite check was negative. The pre-set success rules were not fully met.
Details: [docs/TRANSFER.md](docs/TRANSFER.md). Related work: [GAPS.md](GAPS.md).

## Limitations
- A has only 31 fields in one region and one year; spring wheat and sugar beet have 3 fields each. One field can move the score a lot.
  Fields are patches in the label mask, so two touching fields of one crop count as one. It labels known crop fields and does not separate cropland from other land.
- The mask was drawn on the 14 May image, and its authors warn it may be misaligned on other dates.
- B is one wheat trial over three seasons, so "new season" has just three test cases. All three share the same
  three fertiliser rates, which flatters flight normalisation (tested in the follow-up).
- The 2021 shortwave data is poor: one flight dropped, many plots dropped, nothing used above 1960 nm.
- "Health" here means nitrogen status and yield. Disease, water stress and **soil properties are not covered**.
- A and B use different sensors. **Nothing here shows that a health model works from a satellite.**
- Models used default-style settings with little tuning, so the ranking of CNN against trees is provisional.

## Data (open, no account)
| Set | Licence | Downloaded | Source |
|---|---|---|---|
| HyDACI6, PRISMA L2C, 6 dates, crop mask | CC BY 4.0 | 1.02 GB | https://zenodo.org/records/15830646 |
| Winter-wheat trial, VNIR+SWIR plot means, 2021-23 (Mellor et al. 2026) | CC BY 4.0 | about 160 MB of a 520 MB zip | https://zenodo.org/records/23920683 |
| EnMAP field spectra, Czechia 2023-24 | CC BY 4.0 | about 32 MB of a 528 MB zip | https://zenodo.org/records/14160887 |

PRISMA Product - (c) Italian Space Agency (ASI) 2024. All rights reserved. Data generated by AI4AGRI, Transilvania University of Brasov, under a license from ASI.

Considered and not used:
- **HYPERVIEW 1 (soil):** non-commercial research terms; we found no copy that clearly needs no account.
- **DroughtScope:** 3 GB. **Potato drought and virus sets:** 27-60 GB.
- **EnMAP Pandamatenga (Zenodo 22078009):** rejected as unreliable. The first field coordinates checked lie in South Africa, not
  at the Botswana site it describes, and its metadata still contains a placeholder link.

## Run it
Uses the existing `sar-flood` environment read-only (or any Python 3.12 with numpy, scipy, pandas, scikit-learn, torch, matplotlib, truststore).
CPU only, 3 threads. The full set took roughly 2 hours on a shared laptop, plus the download.

```powershell
cd C:\Users\parth\Downloads\radar\hyperspectral-crops
```
```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\fetch_data.py
```
```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\satellite.py
```
```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\wheat.py
```
```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\wheat_transfer.py
```
```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\wheat_bands.py
```
```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\make_figure.py
```

Follow-up (about 10 minutes, plus a 160 MB download):

```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\fetch_benchmark.py
```
```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\transfer_wheat.py
```
```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\transfer_enmap.py
```
```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\transfer_controls.py
```
```powershell
C:\Users\parth\.venvs\sar-flood\Scripts\python.exe src\make_transfer_figure.py
```

`common.py` holds the models, indices and pre-processing. Scores are in `results/*.json`, logs in `results/*.log`.
