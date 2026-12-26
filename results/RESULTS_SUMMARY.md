# Eight-Basin Drought Benchmark Summary (8 Basins, n = 721,470 Super-Pixels)

- Hardware: **`cuda`** (`NVIDIA GeForce RTX 3080 Ti Laptop GPU`)
- Runtime: **`239.1` seconds**
- Clean rows: **`721,470`** across **8 basins x 8 peak-summer years (`2018 to 2025`)**
- Class balance (`stress_label = 1`): **`24.8%`**
- Strict zero-leakage guard: `ndmi_mean`, `ndmi_anom`, `ndmi_z`, `stress_label`, and `ndvi_anom` excluded from all predictors; `bsi_mean` (SWIR1-bearing) isolated in ablation.

## 1. Classification ROC-AUC (`Strict_NoSWIR` Features)
| proto             |   LightGBM |   LogReg |   ResMLP_CUDA |   XGBoost_GPU |
|:------------------|-----------:|---------:|--------------:|--------------:|
| LOBO              |     0.5901 |   0.5724 |        0.5813 |        0.609  |
| Random5Fold       |     0.9127 |   0.7019 |        0.9302 |        0.9143 |
| SpatialBlock5Fold |     0.908  |   0.6996 |        0.9254 |        0.9094 |
| Temporal          |     0.5991 |   0.541  |        0.5693 |        0.636  |
| ZeroShot_DE_to_US |     0.4978 |   0.4629 |        0.5037 |        0.4954 |
| ZeroShot_US_to_DE |     0.5661 |   0.5141 |        0.5834 |        0.6007 |

## 2. Feature Ablation ROC-AUC (XGBoost)
| proto             |   Climate_Only |   Optical_All_NoNDMI |   Strict_NoSWIR |
|:------------------|---------------:|---------------------:|----------------:|
| LOBO              |         0.4836 |               0.7629 |          0.609  |
| SpatialBlock5Fold |         0.7668 |               0.9426 |          0.9094 |
| Temporal          |         0.4719 |               0.8176 |          0.636  |
| ZeroShot_DE_to_US |         0.4647 |               0.601  |          0.4954 |

## 3. Split-Conformal 90% Prediction Intervals (`ndmi_anom`, XGBoost Regressor)
| scenario   |   rmse |      r2 |   mean_width_90 |   empirical_cov_90 |
|:-----------|-------:|--------:|----------------:|-------------------:|
| LOBO       | 0.1276 | -0.7422 |          0.2259 |             0.6475 |
| Spatial    | 0.0722 |  0.6224 |          0.2134 |             0.887  |
| Temporal   | 0.1233 | -0.0344 |          0.2219 |             0.7421 |
| ZeroShot   | 0.1404 | -1.2243 |          0.1862 |             0.5733 |

## 4. Top Features (XGBoost Gain, `Strict_NoSWIR`)
| feature         |      gain |
|:----------------|----------:|
| median_doy      | 0.100593  |
| ps_tmax_anom_c  | 0.0978055 |
| ps_prcp_anom_mm | 0.0956364 |
| gs_tmax_z       | 0.0876597 |
| gs_hot_days_30c | 0.0862257 |
| gs_prcp_anom_mm | 0.0850784 |
| evi_mean        | 0.082778  |
| water_frac      | 0.0642138 |
| gs_dry_day_frac | 0.0641322 |
| gs_tmax_anom_c  | 0.0637848 |

## 5. Figures
- `figures/protocol_collapse.png` (and `.svg`)
- `figures/lobo_heatmap.png` (and `.svg`)
- `figures/conformal_shift.png` (and `.svg`)
