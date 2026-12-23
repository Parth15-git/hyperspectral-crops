# Gaps found in the literature (searched 23 Dec 2026)

"Not found" means only: not found in the searches listed at the bottom. Most papers were seen as abstracts or
search extracts, not full text, so each "who tried it" entry may be incomplete.

| # | Gap | Source | Who has tried it | Data and laptop enough? | How to measure |
|---|---|---|---|---|---|
| 1 **(chosen)** | Normalising a new flight/scene with its own unlabelled spectra may work only when its mix of plots matches training; what fixes it? | The UAV review lists normalisation recalibration as an option but not plot mix ([Agronomy 2026](https://www.mdpi.com/2073-4395/16/3/364)). In image classification the failure is known ([arXiv 2402.04958](https://arxiv.org/abs/2402.04958), [2411.15204](https://arxiv.org/abs/2411.15204)). The wheat benchmark scales the held-out season with its own spectra ([code](https://github.com/nathanmellor/Hyperspec-CNN)) and has the same fertiliser mix each season | High-N reference ratios are long established for single indices; not found for full-spectrum models with a controlled change of mix | Yes: wheat trial + Czech EnMAP | Season-held-out RMSE / cross-year balanced accuracy under controlled mixes |
| 2 | Wheat yield models fail on a withheld season | [Mellor et al. 2026](https://www.mdpi.com/2072-4292/18/24/4291) report RMSE 1.26-2.54 t/ha there, no consistent winner | The authors: indices, ridge, 1D-CNN, VAE | Yes | RMSE, their split |
| 3 | EnMAP crop maps not tested across years | [Dual-stream ResNet, 2026](https://doi.org/10.3390/rs18060884) leaves cross-year adaptation open | Not found for EnMAP Czechia 2023 to 2024 | Yes | Balanced accuracy, train one year, test the other |
| 4 | Pooled scores inflated by differences between seasons | [Triticale 2026](https://www.mdpi.com/2072-4292/18/22/3993) | The authors, multispectral | Yes | Within- against between-season R2 |
| 5 | No calibrated uncertainty for hyperspectral nitrogen on a new season | [Biogeosciences 2026](https://bg.copernicus.org/articles/23/2235/2026/) covers uncertainty out of distribution; conformal nitrogen work not found | Deep ensembles, distance-based | Partly: only 3 seasons, too few to check coverage | Coverage of 90% intervals |
| 6 | Cross-sensor transfer (drone to satellite) rarely tested | Review above: about 4 of 42 studies | A few | No: no paired open data found that fits here | R2 on the other sensor |
| 7 | Soil nutrients: explainable, onboard-size models | HYPERVIEW 2 | Many entrants | No: data access and licence not suitable here | Challenge score |

**Not novel, stated plainly:** batch-statistics failure under label shift, reference strips / sufficiency index, and scaling a target
domain by itself are all known separately. The contribution tested here is their combination for full-spectrum crop models, measured with controlled mixes.

## Searches made
Season-held-out hyperspectral wheat nitrogen/yield; EnMAP/PRISMA cross-year crop classification; conformal/out-of-distribution crop
traits; per-date z-scoring and cross-year transfer; N-rich strip with hyperspectral ML; flight-mean normalisation and plot composition;
test-time normalisation under label shift (incl. regression); the Mellor paper and code; practitioner forums (returned no usable threads).
