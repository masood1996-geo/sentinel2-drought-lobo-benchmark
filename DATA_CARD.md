# Peak-Summer 8-Basin Sentinel-2 L2A Drought Cube (DE & US, 2018 to 2025)

Analysis-ready GeoParquet super-pixel cubes (`200 m`) for benchmarking **spatial-block vs. temporal vs. Leave-One-Basin-Out (LOBO) vs. cross-continent zero-shot** drought and vegetation moisture-stress prediction, paired with **WMO 1991 to 2020** climate anomalies and **USGS** daily streamflow.

## Download & Mirrors
- **Canonical archive (Zenodo, CC BY 4.0):** https://doi.org/10.5281/zenodo.25689325 (Concept DOI for all versions: https://doi.org/10.5281/zenodo.25689324)
- **Kaggle mirror (no separate DOI):** https://www.kaggle.com/datasets/masoodsultan/sentinel2-drought-lobo-benchmark
- **Companion article:** https://blog.masoodsultan.com/posts/spatial-block-cv-drought-lobo-benchmark

## Contents (`46.0 MB` total)
- **8 basin Parquet files (`721,470` rows, `64/64` basin-years, `2018 to 2025`, peak summer `Jun 15 to Aug 31`):**
  - `de_bavaria_alpine_peak_summer_200m.parquet` (`94,530` rows, `36` spatial folds)
  - `de_harz_forest_peak_summer_200m.parquet` (`90,175` rows, `35` spatial folds)
  - `de_leipzig_ufz_peak_summer_200m.parquet` (`90,511` rows, `36` spatial folds)
  - `de_potsdam_berlin_peak_summer_200m.parquet` (`95,893` rows, `36` spatial folds)
  - `de_rhine_cologne_peak_summer_200m.parquet` (`91,057` rows, `36` spatial folds)
  - `de_spreewald_peak_summer_200m.parquet` (`88,441` rows, `35` spatial folds)
  - `us_wi_madison_peak_summer_200m.parquet` (`103,000` rows, `33` spatial folds)
  - `us_wi_milwaukee_peak_summer_200m.parquet` (`67,863` rows, `33` spatial folds)
- `ghcn_wmo_1991_2020_anomalies_2018_2026.csv` (`322` rows; `DE_BB_SN`, `DE_ALL`, `US_WI`, computed via BigQuery NOAA GHCND against WMO 1991 to 2020 baseline)
- `usgs_wi_daily_discharge_2018_2025.csv` (`32,963` rows; `12` Wisconsin gauges)

## Schema (per basin Parquet)
`region`, `year`, `median_doy`, `block_r`, `block_c`, `spatial_fold`, `x_center`, `y_center`, `ndvi_mean`, `ndvi_std`, `evi_mean`, `ndmi_mean`, `ndwi_mean`, `bsi_mean`, `water_frac`, `ndvi_anom`, `ndmi_anom`, `ndmi_z`, `stress_label` (`1` = moisture stress, `24.8%` positive rate overall).

## Important Preprocessing & Leakage Notes
- **STAC offset bug fix:** Element84 `sentinel-cogs` (`pb=04.00/05.11`) items can declare `offset = -0.1` even when COG pixel values are already zero-offset (`raw_p50 = 527 to 625`). During cube generation, the offset was subtracted **only when `raw_p5 >= 1000`**.
- **Anti-leakage warning:**
  - Exclude `ndmi_mean`, `ndmi_anom`, `ndmi_z`, `stress_label`, and `ndvi_anom` when predicting `stress_label` or `ndmi_anom`.
  - Exclude `bsi_mean` for strict non-SWIR baselines (shares `SWIR1` with `NDMI`).
  - Exclude `median_doy` and regional climate-year rows when testing out-of-distribution basin transfer (they let spatial-block CV fingerprint `(basin, year)` pairs!).

## Reference Benchmark Leaderboard (`XGBoost GPU`, `roc_auc`)
| Feature Set | Spatial Block (280) | Temporal (`2023-25`) | LOBO (8 basins) | Zero-Shot `DE -> US` |
| --- | ---: | ---: | ---: | ---: |
| `Pixel_Only_NoSWIR` | 0.7797 | 0.6455 | **0.6898** | **0.6201** |
| `Pixel_Plus_DOY` | 0.8994 | 0.6032 | 0.5965 | 0.5432 |
| `Pixel_Plus_Clim` | 0.8715 | 0.6433 | 0.5955 | 0.5260 |
| `Strict_NoSWIR_Full` | 0.9094 | 0.6360 | 0.6090 | 0.4954 |
| `Optical_All_NoNDMI` (`+bsi_mean`) | 0.9426 | 0.8176 | 0.7629 | 0.6010 |

- **LOBO Split-Conformal 90% PI Coverage (`ndmi_anom`):** `64.8%` with `Strict_NoSWIR_Full` vs. **`85.9%`** with `Pixel_Only_NoSWIR` (target-basin 2-year recalibration: `85.7%`).

## Data Sources & Attribution
- Derived benchmark tables and metadata: **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), archived on Zenodo (`10.5281/zenodo.25689325`).
- Sentinel-2 L2A COGs: Contains modified Copernicus Sentinel data (`2018 to 2025`), accessed via Element84 Earth Search STAC (free, full, and open Copernicus Sentinel data terms).
- Climate anomalies: NOAA Global Historical Climatology Network Daily (GHCND) via Google Cloud BigQuery public datasets.
- Streamflow: U.S. Geological Survey (USGS) National Water Information System (NWIS, public domain).
- Author: Masood Sultan (`info@masoodsultan.com`, `https://orcid.org/0000-0003-3123-1461`, `https://blog.masoodsultan.com`).
