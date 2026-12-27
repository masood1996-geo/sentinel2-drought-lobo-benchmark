# Sentinel-2 L2A Eight-Basin Drought LOBO Benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25689325.svg)](https://doi.org/10.5281/zenodo.25689325)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset%20Mirror-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/masoodsultan/sentinel2-drought-lobo-benchmark)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)

Reproducible benchmark code, figures, and results examining **basin-year fingerprinting**, **SWIR1/BSI proxy leakage**, and **split-conformal uncertainty collapse** across **721,470 peak-summer 200 m super-pixels** in Germany and the United States (`2018 to 2025`, 64/64 basin-years).

- **Companion article:** https://blog.masoodsultan.com/posts/spatial-block-cv-drought-lobo-benchmark
- **Canonical dataset archive (Zenodo, CC BY 4.0):** https://doi.org/10.5281/zenodo.25689325 (Concept DOI for all versions: https://doi.org/10.5281/zenodo.25689324)
- **Convenience mirror (Kaggle, no separate DOI):** https://www.kaggle.com/datasets/masoodsultan/sentinel2-drought-lobo-benchmark

![Validation protocol collapse across five protocols and four model families](figures/protocol_collapse.png)

## Why Spatial-Block CV Was Not Enough

Most Earth Observation workflows treat spatial-block cross-validation as sufficient protection against leakage. In this 8-basin benchmark (`6` German + `2` US Midwest basins, `280` spatial blocks), even 280-block Spatial CV stayed above `0.90` ROC-AUC while Temporal (`2023 to 2025`), Leave-One-Basin-Out (LOBO), and cross-continent zero-shot transfer (`DE -> US`) dropped sharply.

Feature gain and a four-way ablation isolated the cause:

1. **Basin-year fingerprinting via `median_doy` and regional climate rows:** adding `median_doy` alone inflated Spatial-Block CV by `+0.120` AUC (`0.7797` to `0.8994`) while degrading LOBO (`-0.093`), Temporal (`-0.042`), and `DE -> US` (`-0.077`).
2. **Band-level proxy leakage (`BSI` vs. `NDMI`):** even with all `NDMI` columns excluded, adding `bsi_mean` (which shares `SWIR1` with `NDMI`) inflated Temporal by `+0.182` and LOBO by `+0.154` AUC.
3. **Conformal coverage collapse under shift:** 90% split-conformal intervals for continuous `ndmi_anom` dropped from `88.7%` (Spatial Block) to `64.8%` (LOBO) with shortcut features; switching to `Pixel_Only_NoSWIR` restored LOBO coverage to **`85.9%`** (and `85.7%` with 2-year target-basin recalibration).
4. **Silent STAC metadata offset bug:** Element84 `sentinel-cogs` (`pb=04.00/05.11`) items can declare `offset = -0.1` when pixel values are already zero-offset (`raw_p50 = 527 to 625`). Applying the offset only when `raw_p5 >= 1000` preserved all 64 basin-years cleanly.

## Headline Results

### Classification ROC-AUC (`Strict_NoSWIR` Features)

| Protocol | LogReg | LightGBM | XGBoost GPU | ResMLP CUDA |
| --- | ---: | ---: | ---: | ---: |
| Random 5-Fold | 0.7019 | 0.9127 | 0.9143 | **0.9302** |
| Spatial Block (280 blocks) | 0.6996 | 0.9080 | 0.9094 | **0.9254** |
| Temporal (`2023 to 2025`) | 0.5410 | 0.5991 | **0.6360** | 0.5693 |
| Leave-One-Basin-Out (8 basins) | 0.5724 | 0.5901 | **0.6090** | 0.5813 |
| Zero-Shot `DE -> US` | 0.4629 | 0.4978 | 0.4954 | **0.5037** |
| Zero-Shot `US -> DE` | 0.5141 | 0.5661 | **0.6007** | 0.5834 |

### Fingerprinting & Shared-Band Ablations (`XGBoost GPU`, ROC-AUC)

| Feature Set | Spatial Block | Temporal (`2023 to 2025`) | LOBO (8 basins) | Zero-Shot `DE -> US` |
| --- | ---: | ---: | ---: | ---: |
| **`Pixel_Only_NoSWIR`** (5 optical cols) | 0.7797 | **0.6455** | **0.6898** | **0.6201** |
| `Pixel_Plus_DOY` (+ `median_doy`) | 0.8994 | 0.6032 | 0.5965 | 0.5432 |
| `Pixel_Plus_Clim` (+ regional WMO row) | 0.8715 | 0.6433 | 0.5955 | 0.5260 |
| `Strict_NoSWIR_Full` (+ both) | 0.9094 | 0.6360 | 0.6090 | 0.4954 |
| `Optical_All_NoNDMI` (+ `bsi_mean`, SWIR1 proxy) | 0.9426 | 0.8176 | 0.7629 | 0.6010 |

![Per-basin LOBO ROC-AUC heatmap](figures/lobo_heatmap.png)

![Split-conformal 90% coverage shift across validation regimes](figures/conformal_shift.png)

## Repository Structure

```text
src/
  run_benchmark.py              # Main 5-protocol benchmark, SWIR ablation, conformal regression
  run_ablation_followup.py      # Fingerprinting ablation and 2-year target recalibration
notebooks/
  drought_8basin_lobo_alphaearth.ipynb   # Colab/Kaggle GPU notebook (+ optional Earth Engine hook)
results/                        # Complete CSV tables and summary report
figures/                        # Publication-resolution PNG and SVG figures
data/                           # Expected dataset directory (see DATA_CARD.md)
DATA_CARD.md                    # Schema, basins, STAC offset guard, and source attributions
```

## Dataset Download

The 46.0 MB dataset (8 basin GeoParquet cubes, WMO 1991 to 2020 NOAA GHCND anomalies, USGS daily streamflow, STAC provenance metadata, and SHA-256 checksums) is archived on Zenodo and mirrored on Kaggle:

- **Zenodo (canonical, citable DOI):** https://doi.org/10.5281/zenodo.25689325 (`CC BY 4.0`)
- **Kaggle (one-click GPU notebook mirror):** https://www.kaggle.com/datasets/masoodsultan/sentinel2-drought-lobo-benchmark

Download into `./data` with the Kaggle CLI:

```bash
kaggle datasets download -d masoodsultan/sentinel2-drought-lobo-benchmark -p ./data --unzip
```

Or download directly from Zenodo (no login required) and verify with `SHA256SUMS.txt`. See [data/README.md](data/README.md) and [DATA_CARD.md](DATA_CARD.md) for schema and leakage warnings.

## Quickstart

```bash
pip install -r requirements.txt
python src/run_benchmark.py --data-dir ./data --out-dir ./results --fig-dir ./figures
python src/run_ablation_followup.py --data-dir ./data --out-dir ./results --fig-dir ./figures
```

## License & Citation

Code and benchmark results are released under the [MIT License](LICENSE). The derived benchmark dataset tables are released under **CC BY 4.0** on Zenodo (containing modified Copernicus Sentinel data 2018 to 2025, NOAA GHCND, and USGS NWIS; see [DATA_CARD.md](DATA_CARD.md)).

```bibtex
@dataset{sultan_2026_sentinel2_drought_lobo,
  author    = {Sultan, Masood},
  title     = {Peak-Summer 8-Basin Sentinel-2 L2A Drought LOBO Benchmark Cube (Germany and US, 2018 to 2025)},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25689325},
  url       = {https://doi.org/10.5281/zenodo.25689325}
}
```

- Author: Masood Sultan (`info@masoodsultan.com`)
- Website: https://masoodsultan.com
- Blog: https://blog.masoodsultan.com/posts/spatial-block-cv-drought-lobo-benchmark
- ORCID: https://orcid.org/0000-0003-3123-1461
- Kaggle: https://www.kaggle.com/datasets/masoodsultan/sentinel2-drought-lobo-benchmark
