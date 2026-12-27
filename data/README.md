# Data Directory

Place the eight basin GeoParquet cubes (`*_peak_summer_200m.parquet`), `ghcn_wmo_1991_2020_anomalies_2018_2026.csv`, and `usgs_wi_daily_discharge_2018_2025.csv` in this folder before running `src/run_benchmark.py` or `src/run_ablation_followup.py`.

## Download (`46.0 MB` total)

- **Zenodo (canonical archive + DOI, CC BY 4.0):** https://doi.org/10.5281/zenodo.25689325 (Concept DOI: https://doi.org/10.5281/zenodo.25689324)
- **Kaggle mirror:** https://www.kaggle.com/datasets/masoodsultan/sentinel2-drought-lobo-benchmark

Via Kaggle CLI:

```bash
kaggle datasets download -d masoodsultan/sentinel2-drought-lobo-benchmark -p ./data --unzip
```

Verify downloaded files against `SHA256SUMS.txt` included in the Zenodo and Kaggle bundles.

See [DATA_CARD.md](../DATA_CARD.md) for the schema, preprocessing notes (including the STAC metadata offset guard), and source attributions.
