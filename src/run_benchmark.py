"""Eight-Basin Sentinel-2 L2A Drought & Vegetation Water-Stress Benchmark.

Evaluates Random 5-Fold, Spatial Block (280 blocks), Temporal (2023-2025),
Leave-One-Basin-Out (8 basins), and Zero-Shot Cross-Continent (DE <-> US)
generalization, plus SWIR1/BSI proxy-leakage ablation and split-conformal
90% prediction intervals on continuous NDMI anomalies.
"""
from __future__ import annotations

import json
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
import torch.nn as nn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, mean_squared_error, r2_score, roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

DATA_DIR = Path("./data")
OUT_DIR = Path("./results")
FIG_DIR = Path("./figures")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Strict zero-leakage check: NDMI derivatives and NDVI_anom are NEVER included as predictors
FORBIDDEN = {"ndmi_mean", "ndmi_anom", "ndmi_z", "stress_label", "ndvi_anom"}
CLIMATE_FEATS = [
    "gs_tmax_anom_c", "gs_tmax_z", "gs_hot_days_30c",
    "gs_prcp_anom_mm", "gs_prcp_z", "gs_dry_day_frac",
    "ps_tmax_anom_c", "ps_prcp_anom_mm",
]
FEAT_SETS = {
    "Optical_All_NoNDMI": ["ndvi_mean", "ndvi_std", "evi_mean", "ndwi_mean", "bsi_mean", "water_frac", "median_doy"] + CLIMATE_FEATS,
    "Strict_NoSWIR": ["ndvi_mean", "ndvi_std", "evi_mean", "ndwi_mean", "water_frac", "median_doy"] + CLIMATE_FEATS,
    "Climate_Only": ["median_doy"] + CLIMATE_FEATS,
}
WMO_MAP = {
    "de_leipzig_ufz": "DE_BB_SN",
    "de_spreewald": "DE_BB_SN",
    "de_potsdam_berlin": "DE_BB_SN",
    "de_harz_forest": "DE_ALL",
    "de_rhine_cologne": "DE_ALL",
    "de_bavaria_alpine": "DE_ALL",
    "us_wi_madison": "US_WI",
    "us_wi_milwaukee": "US_WI",
}


class ResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.b1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.b2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.GELU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.inp(x)
        h = self.act(h + self.b1(h))
        h = self.act(h + self.b2(h))
        return self.head(h).squeeze(-1)


def fit_predict_mlp(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, epochs: int = 8, batch_size: int = 4096) -> np.ndarray:
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_tr).astype(np.float32)
    Xte = sc.transform(X_te).astype(np.float32)
    # Keep entire tensor on GPU for faster GPU training.
    Xtr_t = torch.tensor(Xtr, device=DEVICE)
    ytr_t = torch.tensor(y_tr.astype(np.float32), device=DEVICE)
    Xte_t = torch.tensor(Xte, device=DEVICE)
    n = Xtr_t.shape[0]
    model = ResMLP(Xtr.shape[1], hidden=128, dropout=0.15).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    pos_rate = max(1e-3, min(1 - 1e-3, float(y_tr.mean())))
    pw = torch.tensor([(1.0 - pos_rate) / pos_rate], device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = []
        for s in range(0, Xte_t.shape[0], 16384):
            preds.append(torch.sigmoid(model(Xte_t[s:s + 16384])).cpu().numpy())
    return np.concatenate(preds)


def load_data() -> pd.DataFrame:
    files = sorted(DATA_DIR.glob("*.parquet"))
    print(f"Loading {len(files)} GeoParquet cubes from {DATA_DIR} ...")
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)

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
    clim = gs.merge(ps, on=["region", "year"], how="left")
    df["wmo_region"] = df["region"].map(WMO_MAP)
    df = df.merge(clim, left_on=["wmo_region", "year"], right_on=["region", "year"], how="left", suffixes=("", "_wmo"))
    df.drop(columns=[c for c in df.columns if c.endswith("_wmo")], inplace=True)
    df["global_fold"] = df["region"].astype(str) + "_" + df["spatial_fold"].astype(str)

    for name, fcols in FEAT_SETS.items():
        bad = set(fcols) & FORBIDDEN
        if bad:
            raise RuntimeError(f"LEAKAGE DETECTED in {name}: {bad}")
    req = FEAT_SETS["Optical_All_NoNDMI"] + ["stress_label", "ndmi_anom"]
    clean = df.dropna(subset=req).reset_index(drop=True)
    print(f"Clean rows: {len(clean):,} / {len(df):,} | Basins: {clean['region'].nunique()} | Spatial blocks: {clean['global_fold'].nunique()} | stress_label=1: {clean['stress_label'].mean():.3f}")
    return clean


def eval_models_on_split(clean: pd.DataFrame, feat_cols: list[str], protocol: str, split_name: str, tr_idx: np.ndarray, te_idx: np.ndarray, run_mlp: bool = True, run_logreg: bool = True) -> list[dict]:
    X_tr = clean.loc[tr_idx, feat_cols].values.astype(np.float32)
    y_tr = clean.loc[tr_idx, "stress_label"].values.astype(np.int32)
    X_te = clean.loc[te_idx, feat_cols].values.astype(np.float32)
    y_te = clean.loc[te_idx, "stress_label"].values.astype(np.int32)
    if len(np.unique(y_te)) < 2:
        return []
    out = []

    def log(mname: str, p: np.ndarray):
        out.append({
            "protocol": protocol,
            "split": split_name,
            "model": mname,
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "pos_rate_test": round(float(y_te.mean()), 4),
            "roc_auc": round(float(roc_auc_score(y_te, p)), 4),
            "pr_auc": round(float(average_precision_score(y_te, p)), 4),
            "f1": round(float(f1_score(y_te, (p >= 0.5).astype(int))), 4),
        })

    if run_logreg:
        sc = StandardScaler()
        lr_m = LogisticRegression(max_iter=300, class_weight="balanced")
        lr_m.fit(sc.fit_transform(X_tr), y_tr)
        log("LogReg", lr_m.predict_proba(sc.transform(X_te))[:, 1])

    m_lgb = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.06, num_leaves=31, subsample_for_bin=100000, n_jobs=-1, random_state=SEED, verbose=-1)
    m_lgb.fit(X_tr, y_tr)
    log("LightGBM", m_lgb.predict_proba(X_te)[:, 1])

    m_xgb = xgb.XGBClassifier(
        n_estimators=220, learning_rate=0.06, max_depth=6,
        tree_method="hist", device=DEVICE, eval_metric="logloss",
        random_state=SEED, verbosity=0,
    )
    m_xgb.fit(X_tr, y_tr)
    log("XGBoost_GPU" if DEVICE == "cuda" else "XGBoost_CPU", m_xgb.predict_proba(X_te)[:, 1])

    if run_mlp:
        p_mlp = fit_predict_mlp(X_tr, y_tr, X_te, epochs=8, batch_size=4096)
        log("ResMLP_CUDA" if DEVICE == "cuda" else "ResMLP_CPU", p_mlp)
    return out


def run_conformal_regression(clean: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Split-conformal 90% prediction intervals for ndmi_anom under Spatial vs Temporal vs LOBO shift."""
    print("\n=== Split-Conformal 90% Regression (ndmi_anom) ===")
    rows = []

    def eval_conf(scenario: str, label: str, tr_all: np.ndarray, te_idx: np.ndarray):
        # Hold out 20% of training spatial blocks for conformal calibration (strictly no test peeking!)
        tr_blocks = np.array(sorted(clean.loc[tr_all, "global_fold"].unique()))
        rng = np.random.default_rng(SEED)
        rng.shuffle(tr_blocks)
        n_cal = max(1, int(0.2 * len(tr_blocks)))
        cal_set = set(tr_blocks[:n_cal])
        is_cal = clean.loc[tr_all, "global_fold"].isin(cal_set).values
        tr_fit = tr_all[~is_cal]
        cal_idx = tr_all[is_cal]

        reg = xgb.XGBRegressor(n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, random_state=SEED, verbosity=0)
        reg.fit(clean.loc[tr_fit, feat_cols].values.astype(np.float32), clean.loc[tr_fit, "ndmi_anom"].values.astype(np.float32))

        p_cal = reg.predict(clean.loc[cal_idx, feat_cols].values.astype(np.float32))
        y_cal = clean.loc[cal_idx, "ndmi_anom"].values.astype(np.float32)
        res = np.abs(y_cal - p_cal)
        q90 = float(np.quantile(res, 0.90))

        p_te = reg.predict(clean.loc[te_idx, feat_cols].values.astype(np.float32))
        y_te = clean.loc[te_idx, "ndmi_anom"].values.astype(np.float32)
        cov = float(np.mean(np.abs(y_te - p_te) <= q90))
        rmse = float(np.sqrt(mean_squared_error(y_te, p_te)))
        r2 = float(r2_score(y_te, p_te))
        rows.append({
            "scenario": scenario,
            "split": label,
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
            "q90_halfwidth": round(q90, 4),
            "mean_width_90": round(2 * q90, 4),
            "empirical_cov_90": round(cov, 4),
            "n_test": int(len(te_idx)),
        })
        print(f"  {scenario:10s} | {label:20s} | RMSE={rmse:.4f} R2={r2:.3f} | PI90_cov={100*cov:.1f}% width={2*q90:.4f}")

    # Spatial 5-fold (1 fold representative + all 5 averaged)
    gkf = GroupKFold(n_splits=5)
    for f, (tr, te) in enumerate(gkf.split(clean, groups=clean["global_fold"])):
        eval_conf("Spatial", f"Fold_{f}", tr, te)
    # Temporal
    tr_t = clean.index[clean["year"] <= 2022].values
    te_t = clean.index[clean["year"] >= 2023].values
    eval_conf("Temporal", "2023_2025", tr_t, te_t)
    # LOBO all 8 basins
    for b in sorted(clean["region"].unique()):
        tr_b = clean.index[clean["region"] != b].values
        te_b = clean.index[clean["region"] == b].values
        eval_conf("LOBO", b, tr_b, te_b)
    # Zero-shot DE -> US and US -> DE
    de_idx = clean.index[clean["region"].str.startswith("de_")].values
    us_idx = clean.index[clean["region"].str.startswith("us_")].values
    eval_conf("ZeroShot", "DE_to_US", de_idx, us_idx)
    eval_conf("ZeroShot", "US_to_DE", us_idx, de_idx)
    return pd.DataFrame(rows)


def make_figures(cls_df: pd.DataFrame, conf_df: pd.DataFrame, abl_df: pd.DataFrame) -> None:
    # Fig 1: Protocol Degradation (ROC-AUC across all 5 protocols x 4 models)
    order = ["Random5Fold", "SpatialBlock5Fold", "Temporal", "LOBO", "ZeroShot_DE_to_US", "ZeroShot_US_to_DE"]
    p_df = cls_df.copy()
    p_df["proto_plot"] = np.where(p_df["protocol"] == "ZeroShot", "ZeroShot_" + p_df["split"], p_df["protocol"])
    models = list(p_df["model"].unique())
    colors = {"LogReg": "#64748b", "LightGBM": "#0F766E", "XGBoost_GPU": "#1F3864", "XGBoost_CPU": "#1F3864", "ResMLP_CUDA": "#B45309", "ResMLP_CPU": "#B45309"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.55, 1.0]}, dpi=300)
    fig.patch.set_facecolor("white")
    x = np.arange(len(order))
    w = 0.8 / max(1, len(models))
    for mi, m in enumerate(models):
        means, stds = [], []
        for pr in order:
            sub = p_df[(p_df["proto_plot"] == pr) & (p_df["model"] == m)]["roc_auc"]
            means.append(sub.mean() if len(sub) else np.nan)
            stds.append(sub.std() if len(sub) > 1 else 0.0)
        bars = ax1.bar(x + (mi - (len(models) - 1) / 2) * w, means, width=w, yerr=stds, capsize=2, label=m, color=colors.get(m, "#334155"), error_kw={"lw": 0.9})
        for bar, mv in zip(bars, means):
            if np.isfinite(mv):
                ax1.text(bar.get_x() + bar.get_width() / 2, mv + 0.012, f"{mv:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax1.axhline(0.5, ls="--", color="#94a3b8", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Random\n5-Fold", "Spatial\nBlock", "Temporal\n2023-25", "LOBO\n(8 Basins)", "Zero-Shot\nDE -> US", "Zero-Shot\nUS -> DE"], fontsize=8.2)
    ax1.set_ylim(0.35, 1.06)
    ax1.set_ylabel("ROC-AUC (Strict No-SWIR Features)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Validation Protocol Rigor vs. Generalization", fontsize=10.4, fontweight="bold", color="#1F3864", pad=9)
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", fontsize=7.8)
    ax1.grid(axis="y", ls="--", alpha=0.32)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B: Feature Ablation (Optical_All_NoNDMI vs Strict_NoSWIR vs Climate_Only on XGBoost)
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
                ax2.text(bar.get_x() + bar.get_width() / 2, mv + 0.012, f"{mv:.2f}", ha="center", va="bottom", fontsize=6.2)
    ax2.axhline(0.5, ls="--", color="#94a3b8", lw=1.0)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(["Spatial\nBlock", "Temporal\n2023-25", "LOBO\n(8 Basins)", "DE -> US"], fontsize=8.2)
    ax2.set_ylim(0.35, 1.06)
    ax2.set_ylabel("ROC-AUC (XGBoost)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Feature Ablation (Leakage Guard Check)", fontsize=10.4, fontweight="bold", color="#1F3864", pad=9)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", fontsize=7.6)
    ax2.grid(axis="y", ls="--", alpha=0.32)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Eight-Basin Sentinel-2 Peak-Summer Drought Stress (n = 721,470 Super-Pixels, 2018 to 2025)", fontsize=11.3, fontweight="bold", color="#0f172a", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "protocol_collapse.png", dpi=300)
    fig.savefig(FIG_DIR / "protocol_collapse.svg")
    plt.close(fig)

    # Fig 2: Per-Basin LOBO ROC-AUC Heatmap (8 basins x 4 models)
    lobo = cls_df[cls_df["protocol"] == "LOBO"].pivot(index="split", columns="model", values="roc_auc")
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300)
    im = ax.imshow(lobo.values, cmap="YlGnBu", vmin=0.45, vmax=0.95, aspect="auto")
    ax.set_xticks(np.arange(len(lobo.columns)))
    ax.set_xticklabels(list(lobo.columns), fontsize=8.8, fontweight="bold")
    ax.set_yticks(np.arange(len(lobo.index)))
    ax.set_yticklabels(list(lobo.index), fontsize=8.8)
    for i in range(lobo.shape[0]):
        for j in range(lobo.shape[1]):
            v = lobo.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white" if v > 0.72 else "#0f172a")
    plt.colorbar(im, ax=ax, label="ROC-AUC (Strict No-SWIR)")
    ax.set_title("Leave-One-Basin-Out (LOBO) Transfer Performance Across All 8 Basins", fontsize=10.6, fontweight="bold", color="#1F3864", pad=10)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "lobo_heatmap.png", dpi=300)
    fig.savefig(FIG_DIR / "lobo_heatmap.svg")
    plt.close(fig)

    # Fig 3: Split-Conformal 90% Coverage Under Distribution Shift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2), dpi=300)
    sc_order = ["Spatial", "Temporal", "LOBO", "ZeroShot"]
    cov_vals = [100 * conf_df[conf_df["scenario"] == s]["empirical_cov_90"].mean() for s in sc_order]
    r2_vals = [conf_df[conf_df["scenario"] == s]["r2"].mean() for s in sc_order]
    xs = np.arange(len(sc_order))
    b1 = ax1.bar(xs, cov_vals, color=["#0F766E", "#B45309", "#1F3864", "#B91C1C"], width=0.58)
    ax1.axhline(90.0, ls="--", color="#0f172a", lw=1.2, label="Nominal 90% target")
    for bar, v in zip(b1, cov_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(xs); ax1.set_xticklabels(sc_order, fontsize=9)
    ax1.set_ylim(0, 108); ax1.set_ylabel("Empirical 90% PI Coverage (%)")
    ax1.set_title("A. Split-Conformal Coverage Under Shift", fontsize=10.2, fontweight="bold", color="#1F3864")
    ax1.legend(frameon=False, fontsize=8.2)
    ax1.grid(axis="y", ls="--", alpha=0.3); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    b2 = ax2.bar(xs, r2_vals, color=["#0F766E", "#B45309", "#1F3864", "#B91C1C"], width=0.58)
    ax2.axhline(0.0, ls="-", color="#0f172a", lw=0.9)
    for bar, v in zip(b2, r2_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + (0.03 if v >= 0 else -0.07), f"{v:.3f}", ha="center", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(xs); ax2.set_xticklabels(sc_order, fontsize=9)
    ax2.set_ylabel("Out-of-Sample R^2 (ndmi_anom)")
    ax2.set_title("B. Continuous Moisture Anomaly Skill (XGBoost)", fontsize=10.2, fontweight="bold", color="#1F3864")
    ax2.grid(axis="y", ls="--", alpha=0.3); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.suptitle("Uncertainty Calibration and Continuous Anomaly Prediction Across Distribution Shifts", fontsize=10.8, fontweight="bold", color="#0f172a", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "conformal_shift.png", dpi=300)
    fig.savefig(FIG_DIR / "conformal_shift.svg")
    plt.close(fig)


def main() -> int:
    global DATA_DIR, OUT_DIR, FIG_DIR
    parser = argparse.ArgumentParser(description="Eight-basin Sentinel-2 drought benchmark")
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
    print(f"=== Eight-Basin Drought Benchmark | Device: {DEVICE} " + (torch.cuda.get_device_name(0) if DEVICE == "cuda" else "") + " ===")
    clean = load_data()

    # 1. Main Classification Suite on Strict_NoSWIR (zero SWIR1/BSI/NDMI leakage!)
    cls_rows = []
    f_strict = FEAT_SETS["Strict_NoSWIR"]

    print("\n--- [1/5] Random 5-Fold CV (naive baseline) ---")
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for f, (tr, te) in enumerate(kf.split(clean)):
        cls_rows.extend(eval_models_on_split(clean, f_strict, "Random5Fold", f"F{f}", tr, te))

    print("--- [2/5] Spatial Block 5-Fold CV ---")
    gkf = GroupKFold(n_splits=5)
    for f, (tr, te) in enumerate(gkf.split(clean, groups=clean["global_fold"])):
        cls_rows.extend(eval_models_on_split(clean, f_strict, "SpatialBlock5Fold", f"F{f}", tr, te))

    print("--- [3/5] Temporal Holdout (2018-2022 -> 2023-2025) ---")
    tr_t = clean.index[clean["year"] <= 2022].values
    te_t = clean.index[clean["year"] >= 2023].values
    cls_rows.extend(eval_models_on_split(clean, f_strict, "Temporal", "2023_2025", tr_t, te_t))

    print("--- [4/5] Leave-One-Basin-Out (LOBO, all 8 basins) ---")
    for b in sorted(clean["region"].unique()):
        tr_b = clean.index[clean["region"] != b].values
        te_b = clean.index[clean["region"] == b].values
        res = eval_models_on_split(clean, f_strict, "LOBO", b, tr_b, te_b)
        cls_rows.extend(res)
        print(f"  {b:20s}: " + " | ".join(f"{r['model']}={r['roc_auc']:.3f}" for r in res))

    print("--- [5/5] Zero-Shot Cross-Continent (DE<->US) ---")
    de_idx = clean.index[clean["region"].str.startswith("de_")].values
    us_idx = clean.index[clean["region"].str.startswith("us_")].values
    cls_rows.extend(eval_models_on_split(clean, f_strict, "ZeroShot", "DE_to_US", de_idx, us_idx))
    cls_rows.extend(eval_models_on_split(clean, f_strict, "ZeroShot", "US_to_DE", us_idx, de_idx))

    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(OUT_DIR / "classification_results.csv", index=False)

    # 2. Feature Ablation (XGBoost CUDA) comparing Climate_Only vs Strict_NoSWIR vs Optical_All_NoNDMI
    print("\n=== Feature Ablations (XGBoost) ===")
    abl_rows = []
    for fs_name, fcols in FEAT_SETS.items():
        # SpatialBlock5Fold
        for f, (tr, te) in enumerate(gkf.split(clean, groups=clean["global_fold"])):
            X_tr, y_tr = clean.loc[tr, fcols].values.astype(np.float32), clean.loc[tr, "stress_label"].values
            X_te, y_te = clean.loc[te, fcols].values.astype(np.float32), clean.loc[te, "stress_label"].values
            m = xgb.XGBClassifier(n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, eval_metric="logloss", random_state=SEED, verbosity=0)
            m.fit(X_tr, y_tr); p = m.predict_proba(X_te)[:, 1]
            abl_rows.append({"feature_set": fs_name, "protocol": "SpatialBlock5Fold", "split": f"F{f}", "roc_auc": round(float(roc_auc_score(y_te, p)), 4)})
        # Temporal
        m = xgb.XGBClassifier(n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, eval_metric="logloss", random_state=SEED, verbosity=0)
        m.fit(clean.loc[tr_t, fcols].values.astype(np.float32), clean.loc[tr_t, "stress_label"].values)
        p = m.predict_proba(clean.loc[te_t, fcols].values.astype(np.float32))[:, 1]
        abl_rows.append({"feature_set": fs_name, "protocol": "Temporal", "split": "2023_2025", "roc_auc": round(float(roc_auc_score(clean.loc[te_t, "stress_label"].values, p)), 4)})
        # LOBO
        for b in sorted(clean["region"].unique()):
            tr_b = clean.index[clean["region"] != b].values
            te_b = clean.index[clean["region"] == b].values
            m = xgb.XGBClassifier(n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, eval_metric="logloss", random_state=SEED, verbosity=0)
            m.fit(clean.loc[tr_b, fcols].values.astype(np.float32), clean.loc[tr_b, "stress_label"].values)
            p = m.predict_proba(clean.loc[te_b, fcols].values.astype(np.float32))[:, 1]
            abl_rows.append({"feature_set": fs_name, "protocol": "LOBO", "split": b, "roc_auc": round(float(roc_auc_score(clean.loc[te_b, "stress_label"].values, p)), 4)})
        # DE -> US
        m = xgb.XGBClassifier(n_estimators=220, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, eval_metric="logloss", random_state=SEED, verbosity=0)
        m.fit(clean.loc[de_idx, fcols].values.astype(np.float32), clean.loc[de_idx, "stress_label"].values)
        p = m.predict_proba(clean.loc[us_idx, fcols].values.astype(np.float32))[:, 1]
        abl_rows.append({"feature_set": fs_name, "protocol": "ZeroShot", "split": "DE_to_US", "roc_auc": round(float(roc_auc_score(clean.loc[us_idx, "stress_label"].values, p)), 4)})
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(OUT_DIR / "ablation_results.csv", index=False)

    # 3. Feature Importance (gain) on full Strict_NoSWIR XGBoost model
    m_full = xgb.XGBClassifier(n_estimators=250, learning_rate=0.06, max_depth=6, tree_method="hist", device=DEVICE, eval_metric="logloss", random_state=SEED, verbosity=0)
    m_full.fit(clean[f_strict].values.astype(np.float32), clean["stress_label"].values)
    fi = pd.DataFrame({"feature": f_strict, "gain": m_full.feature_importances_}).sort_values("gain", ascending=False)
    fi.to_csv(OUT_DIR / "feature_importance.csv", index=False)

    # 4. Split-Conformal Regression
    conf_df = run_conformal_regression(clean, f_strict)
    conf_df.to_csv(OUT_DIR / "conformal_regression_results.csv", index=False)

    # 5. Figures
    make_figures(cls_df, conf_df, abl_df)

    # 6. Markdown Summary Report
    p_cls = cls_df.copy()
    p_cls["proto"] = np.where(p_cls["protocol"] == "ZeroShot", "ZeroShot_" + p_cls["split"], p_cls["protocol"])
    piv = p_cls.pivot_table(index="proto", columns="model", values="roc_auc", aggfunc="mean").round(4)
    abl_p = abl_df.copy()
    abl_p["proto"] = np.where(abl_p["protocol"] == "ZeroShot", "ZeroShot_" + abl_p["split"], abl_p["protocol"])
    abl_piv = abl_p.pivot_table(index="proto", columns="feature_set", values="roc_auc", aggfunc="mean").round(4)
    conf_sum = conf_df.groupby("scenario")[["rmse", "r2", "mean_width_90", "empirical_cov_90"]].mean().round(4)

    elapsed = time.time() - t0
    md = [
        "# Eight-Basin Drought Benchmark Summary (n = 721,470 Super-Pixels)",
        "",
        f"- Hardware: **`{DEVICE}`** " + (f"(`{torch.cuda.get_device_name(0)}`)" if DEVICE == "cuda" else ""),
        f"- Runtime: **`{elapsed:.1f}` seconds**",
        f"- Clean rows: **`{len(clean):,}`** across **8 basins x 8 peak-summer years (`2018 to 2025`)**",
        f"- Class balance (`stress_label = 1`): **`{100*clean['stress_label'].mean():.1f}%`**",
        "- Strict zero-leakage guard: `ndmi_mean`, `ndmi_anom`, `ndmi_z`, `stress_label`, and `ndvi_anom` excluded from all predictors; `bsi_mean` (SWIR1-bearing) isolated in ablation.",
        "",
        "## 1. Classification ROC-AUC (`Strict_NoSWIR` Features)",
        piv.to_markdown(),
        "",
        "## 2. Feature Ablation ROC-AUC (XGBoost)",
        abl_piv.to_markdown(),
        "",
        "## 3. Split-Conformal 90% Prediction Intervals (`ndmi_anom`, XGBoost Regressor)",
        conf_sum.to_markdown(),
        "",
        "## 4. Top Features (XGBoost Gain, `Strict_NoSWIR`)",
        fi.head(10).to_markdown(index=False),
        "",
        "## 5. Figures",
        "- `protocol_collapse.png` (and `.svg`)",
        "- `lobo_heatmap.png` (and `.svg`)",
        "- `conformal_shift.png` (and `.svg`)",
        "",
    ]
    (OUT_DIR / "RESULTS_SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nDONE in {elapsed:.1f}s -> {OUT_DIR}")
    print("\n=== HEADLINE ROC-AUC (Strict_NoSWIR) ===")
    print(piv)
    print("\n=== FEATURE ABLATION (XGBoost) ===")
    print(abl_piv)
    print("\n=== CONFORMAL 90% REGRESSION ===")
    print(conf_sum)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
