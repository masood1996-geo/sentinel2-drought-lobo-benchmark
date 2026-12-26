"""Basin-year fingerprinting ablation and target-basin conformal recalibration.

1) Isolates median_doy and regional climate scalars on XGBoost:
   Pixel_Only_NoSWIR vs. Pixel_Plus_DOY vs. Pixel_Plus_Clim vs. Strict_NoSWIR_Full.
2) Compares source-basin split-conformal 90% PI calibration against 2-year
   target-basin recalibration (2018-2019 -> 2020-2025) under LOBO shift.
3) Renders figures/protocol_collapse.{png,svg}.
"""
from __future__ import annotations

import time
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import roc_auc_score, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")

DATA_DIR = Path("./data")
OUT_DIR = Path("./results")
FIG_DIR = Path("./figures")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

CLIMATE_FEATS = [
    "gs_tmax_anom_c", "gs_tmax_z", "gs_hot_days_30c",
    "gs_prcp_anom_mm", "gs_prcp_z", "gs_dry_day_frac",
    "ps_tmax_anom_c", "ps_prcp_anom_mm",
]
PIXEL_STRICT = ["ndvi_mean", "ndvi_std", "evi_mean", "ndwi_mean", "water_frac"]
WMO_MAP = {
    "de_leipzig_ufz": "DE_BB_SN", "de_spreewald": "DE_BB_SN", "de_potsdam_berlin": "DE_BB_SN",
    "de_harz_forest": "DE_ALL", "de_rhine_cologne": "DE_ALL", "de_bavaria_alpine": "DE_ALL",
    "us_wi_madison": "US_WI", "us_wi_milwaukee": "US_WI",
}

NEW_SETS = {
    "Pixel_Only_NoSWIR": PIXEL_STRICT,
    "Pixel_Plus_DOY": PIXEL_STRICT + ["median_doy"],
    "Pixel_Plus_Clim": PIXEL_STRICT + CLIMATE_FEATS,
    "Strict_NoSWIR_Full": PIXEL_STRICT + ["median_doy"] + CLIMATE_FEATS,
}


def load_data() -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(p) for p in sorted(DATA_DIR.glob("*.parquet"))], ignore_index=True)
    wmo = pd.read_csv(DATA_DIR / "ghcn_wmo_1991_2020_anomalies_2018_2026.csv")
    gs = wmo[wmo["month"].between(5, 9)].groupby(["region", "year"], as_index=False).agg(
        gs_tmax_anom_c=("tmax_anom_vs_1991_2020_c", "mean"),
        gs_tmax_z=("tmax_zscore_wmo", "mean"),
        gs_hot_days_30c=("hot_days_30c", "sum"),
        gs_prcp_anom_mm=("prcp_anom_mm", "sum"),
        gs_prcp_z=("prcp_zscore_wmo", "mean"),
        gs_dry_day_frac=("dry_day_frac", "mean"),
    )
    ps = wmo[wmo["month"].between(6, 8)].groupby(["region", "year"], as_index=False).agg(
        ps_tmax_anom_c=("tmax_anom_vs_1991_2020_c", "mean"),
        ps_prcp_anom_mm=("prcp_anom_mm", "sum"),
    )
    df["wmo_region"] = df["region"].map(WMO_MAP)
    df = df.merge(gs.merge(ps, on=["region", "year"]), left_on=["wmo_region", "year"], right_on=["region", "year"], how="left", suffixes=("", "_wmo"))
    df.drop(columns=[c for c in df.columns if c.endswith("_wmo")], inplace=True)
    df["global_fold"] = df["region"].astype(str) + "_" + df["spatial_fold"].astype(str)
    return df.dropna(subset=PIXEL_STRICT + ["median_doy", "stress_label", "ndmi_anom"] + CLIMATE_FEATS).reset_index(drop=True)


def polish_fig1() -> None:
    cls_df = pd.read_csv(OUT_DIR / "classification_results.csv")
    abl_df = pd.read_csv(OUT_DIR / "ablation_results.csv")
    order = ["Random5Fold", "SpatialBlock5Fold", "Temporal", "LOBO", "ZeroShot_DE_to_US", "ZeroShot_US_to_DE"]
    p_df = cls_df.copy()
    p_df["proto_plot"] = np.where(p_df["protocol"] == "ZeroShot", "ZeroShot_" + p_df["split"], p_df["protocol"])
    models = ["LogReg", "LightGBM", "XGBoost_GPU", "ResMLP_CUDA"]
    colors = {"LogReg": "#64748b", "LightGBM": "#0F766E", "XGBoost_GPU": "#1F3864", "ResMLP_CUDA": "#B45309"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), gridspec_kw={"width_ratios": [1.55, 1.0]}, dpi=300)
    fig.patch.set_facecolor("white")
    x = np.arange(len(order))
    w = 0.19
    for mi, m in enumerate(models):
        means, stds = [], []
        for pr in order:
            sub = p_df[(p_df["proto_plot"] == pr) & (p_df["model"] == m)]["roc_auc"]
            means.append(sub.mean() if len(sub) else np.nan)
            stds.append(sub.std() if len(sub) > 1 else 0.0)
        bars = ax1.bar(x + (mi - 1.5) * w, means, width=w, yerr=stds, capsize=2, label=m, color=colors[m], error_kw={"lw": 0.9, "ecolor": "#1e293b"})
        for bar, mv, sd in zip(bars, means, stds):
            if np.isfinite(mv):
                y_txt = mv + (sd if sd > 0 else 0) + 0.015
                ax1.text(bar.get_x() + bar.get_width() / 2, min(1.03, y_txt), f"{mv:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax1.axhline(0.5, ls="--", color="#94a3b8", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Random\n5-Fold", "Spatial\nBlock", "Temporal\n2023-25", "LOBO\n(8 Basins)", "Zero-Shot\nDE -> US", "Zero-Shot\nUS -> DE"], fontsize=8.3)
    ax1.set_ylim(0.35, 1.12)
    ax1.set_ylabel("ROC-AUC (Strict No-SWIR Features)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Validation Protocol Rigor vs. Generalization", fontsize=10.4, fontweight="bold", color="#1F3864", pad=9)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=8.2)
    ax1.grid(axis="y", ls="--", alpha=0.32)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    ab_order = ["SpatialBlock5Fold", "Temporal", "LOBO", "ZeroShot_DE_to_US"]
    ab_df = abl_df.copy()
    ab_df["proto_plot"] = np.where(ab_df["protocol"] == "ZeroShot", "ZeroShot_" + ab_df["split"], ab_df["protocol"])
    sets = ["Climate_Only", "Strict_NoSWIR", "Optical_All_NoNDMI"]
    s_cols = {"Climate_Only": "#94a3b8", "Strict_NoSWIR": "#1F3864", "Optical_All_NoNDMI": "#B45309"}
    xa = np.arange(len(ab_order))
    wa = 0.25
    for si, fs in enumerate(sets):
        vals = [ab_df[(ab_df["proto_plot"] == pr) & (ab_df["feature_set"] == fs)]["roc_auc"].mean() for pr in ab_order]
        bars = ax2.bar(xa + (si - 1) * wa, vals, width=wa, label=fs, color=s_cols[fs])
        for bar, mv in zip(bars, vals):
            if np.isfinite(mv):
                ax2.text(bar.get_x() + bar.get_width() / 2, mv + 0.015, f"{mv:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax2.axhline(0.5, ls="--", color="#94a3b8", lw=1.0)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(["Spatial\nBlock", "Temporal\n2023-25", "LOBO\n(8 Basins)", "DE -> US"], fontsize=8.3)
    ax2.set_ylim(0.35, 1.12)
    ax2.set_ylabel("ROC-AUC (XGBoost)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Feature Ablation (Leakage Guard Check)", fontsize=10.4, fontweight="bold", color="#1F3864", pad=9)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=7.6)
    ax2.grid(axis="y", ls="--", alpha=0.32)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Eight-Basin Sentinel-2 Peak-Summer Drought Stress (n = 721,470 Super-Pixels, 2018 to 2025)", fontsize=11.3, fontweight="bold", color="#0f172a", y=0.98)
    plt.tight_layout(rect=[0, 0.09, 1, 0.94])
    fig.savefig(FIG_DIR / "protocol_collapse.png", dpi=300)
    fig.savefig(FIG_DIR / "protocol_collapse.svg")
    plt.close(fig)
    print("Polished protocol_collapse.png / .svg")


def main() -> int:
    global DATA_DIR, OUT_DIR, FIG_DIR
    parser = argparse.ArgumentParser(description="Fingerprinting ablation and conformal recalibration")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--out-dir", type=Path, default=Path("./results"))
    parser.add_argument("--fig-dir", type=Path, default=Path("./figures"))
    args = parser.parse_args()
    DATA_DIR = args.data_dir
    OUT_DIR = args.out_dir
    FIG_DIR = args.fig_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    polish_fig1()
    clean = load_data()
    gkf = GroupKFold(n_splits=5)
    tr_t = clean.index[clean["year"] <= 2022].values
    te_t = clean.index[clean["year"] >= 2023].values
    de_idx = clean.index[clean["region"].str.startswith("de_")].values
    us_idx = clean.index[clean["region"].str.startswith("us_")].values

    print("\n=== Fingerprinting Ablation (XGBoost CUDA) ===")
    rows = []
    for sname, fcols in NEW_SETS.items():
        # SpatialBlock 5-fold
        aucs_sp = []
        for f, (tr, te) in enumerate(gkf.split(clean, groups=clean["global_fold"])):
            m = xgb.XGBClassifier(n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, eval_metric="logloss", random_state=SEED, verbosity=0)
            m.fit(clean.loc[tr, fcols].values.astype(np.float32), clean.loc[tr, "stress_label"].values)
            p = m.predict_proba(clean.loc[te, fcols].values.astype(np.float32))[:, 1]
            aucs_sp.append(roc_auc_score(clean.loc[te, "stress_label"].values, p))
        rows.append({"feature_set": sname, "protocol": "SpatialBlock", "roc_auc": round(float(np.mean(aucs_sp)), 4)})
        # Temporal
        m = xgb.XGBClassifier(n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, eval_metric="logloss", random_state=SEED, verbosity=0)
        m.fit(clean.loc[tr_t, fcols].values.astype(np.float32), clean.loc[tr_t, "stress_label"].values)
        p = m.predict_proba(clean.loc[te_t, fcols].values.astype(np.float32))[:, 1]
        rows.append({"feature_set": sname, "protocol": "Temporal", "roc_auc": round(float(roc_auc_score(clean.loc[te_t, "stress_label"].values, p)), 4)})
        # LOBO
        aucs_lb = []
        for b in sorted(clean["region"].unique()):
            tr_b = clean.index[clean["region"] != b].values
            te_b = clean.index[clean["region"] == b].values
            m = xgb.XGBClassifier(n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, eval_metric="logloss", random_state=SEED, verbosity=0)
            m.fit(clean.loc[tr_b, fcols].values.astype(np.float32), clean.loc[tr_b, "stress_label"].values)
            p = m.predict_proba(clean.loc[te_b, fcols].values.astype(np.float32))[:, 1]
            aucs_lb.append(roc_auc_score(clean.loc[te_b, "stress_label"].values, p))
        rows.append({"feature_set": sname, "protocol": "LOBO", "roc_auc": round(float(np.mean(aucs_lb)), 4)})
        # Zero-Shot DE->US
        m = xgb.XGBClassifier(n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, eval_metric="logloss", random_state=SEED, verbosity=0)
        m.fit(clean.loc[de_idx, fcols].values.astype(np.float32), clean.loc[de_idx, "stress_label"].values)
        p = m.predict_proba(clean.loc[us_idx, fcols].values.astype(np.float32))[:, 1]
        rows.append({"feature_set": sname, "protocol": "DE_to_US", "roc_auc": round(float(roc_auc_score(clean.loc[us_idx, "stress_label"].values, p)), 4)})

    fp_df = pd.DataFrame(rows)
    fp_df.to_csv(OUT_DIR / "fingerprinting_ablation.csv", index=False)
    print(fp_df.pivot(index="protocol", columns="feature_set", values="roc_auc"))

    # Few-shot Conformal Recalibration on LOBO (source-cal vs. target 2018-2019 cal -> test 2020-2025)
    print("\n=== Few-Shot Split-Conformal Recalibration (LOBO 8 Basins, Pixel_Only_NoSWIR) ===")
    rc_rows = []
    for b in sorted(clean["region"].unique()):
        tr_b = clean.index[clean["region"] != b].values
        cal_src_blocks = sorted(clean.loc[tr_b, "global_fold"].unique())
        rng = np.random.default_rng(SEED)
        rng.shuffle(cal_src_blocks)
        src_cal_set = set(cal_src_blocks[:max(1, int(0.2 * len(cal_src_blocks)))])
        is_src_cal = clean.loc[tr_b, "global_fold"].isin(src_cal_set).values
        tr_fit = tr_b[~is_src_cal]
        src_cal = tr_b[is_src_cal]

        te_cal_tgt = clean.index[(clean["region"] == b) & (clean["year"] <= 2019)].values
        te_eval = clean.index[(clean["region"] == b) & (clean["year"] >= 2020)].values

        reg = xgb.XGBRegressor(n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, random_state=SEED, verbosity=0)
        reg.fit(clean.loc[tr_fit, PIXEL_STRICT].values.astype(np.float32), clean.loc[tr_fit, "ndmi_anom"].values.astype(np.float32))

        q_src = float(np.quantile(np.abs(clean.loc[src_cal, "ndmi_anom"].values - reg.predict(clean.loc[src_cal, PIXEL_STRICT].values.astype(np.float32))), 0.90))
        q_tgt = float(np.quantile(np.abs(clean.loc[te_cal_tgt, "ndmi_anom"].values - reg.predict(clean.loc[te_cal_tgt, PIXEL_STRICT].values.astype(np.float32))), 0.90))

        p_ev = reg.predict(clean.loc[te_eval, PIXEL_STRICT].values.astype(np.float32))
        y_ev = clean.loc[te_eval, "ndmi_anom"].values
        cov_src = float(np.mean(np.abs(y_ev - p_ev) <= q_src))
        cov_tgt = float(np.mean(np.abs(y_ev - p_ev) <= q_tgt))
        rc_rows.append({
            "basin": b,
            "cov90_source_cal": round(cov_src, 4),
            "width_source_cal": round(2 * q_src, 4),
            "cov90_target_2yr_cal": round(cov_tgt, 4),
            "width_target_2yr_cal": round(2 * q_tgt, 4),
        })
        print(f"  {b:20s}: src_cov={100*cov_src:.1f}% (w={2*q_src:.3f}) -> tgt_2yr_cov={100*cov_tgt:.1f}% (w={2*q_tgt:.3f})")

    rc_df = pd.DataFrame(rc_rows)
    rc_df.to_csv(OUT_DIR / "conformal_recalibration.csv", index=False)
    print(f"MEAN: src_cov={100*rc_df['cov90_source_cal'].mean():.1f}% -> tgt_2yr_cov={100*rc_df['cov90_target_2yr_cal'].mean():.1f}% | Done in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
