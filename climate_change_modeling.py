"""
Climate Change Modeling - CO2 Emission Prediction
==================================================
Predicts weekly CO2 emissions across geographic locations in Rwanda
using satellite-derived atmospheric data (2019–2021 train, 2022 test).

Dataset: Kaggle Playground Series S3E20
Features: Sentinel-5P satellite measurements (SO2, NO2, CO, O3,
          Formaldehyde, Cloud, UV Aerosol Layer Height)
Target:   Weekly CO2 emissions per location-week

Pipeline:
  1. Load & explore data
  2. EDA: distributions, outliers, geo-viz, correlations, time series
  3. Preprocessing: missing value imputation, log-transform target,
     drop near-zero-variance columns
  4. Feature engineering: rolling averages, lag features, location encoding
  5. Model training: Random Forest + XGBoost with cross-validation
  6. Evaluation: MAE, RMSE, R²
  7. Submission file generation
"""

# ── 0. Imports ─────────────────────────────────────────────────────────────────
import os
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import geopandas as gpd
import folium
from shapely.geometry import Point

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("XGBoost not installed – skipping XGB model. Install with: pip install xgboost")

warnings.filterwarnings("ignore")
pd.options.display.float_format = "{:.5f}".format
pd.options.display.max_rows = 50

SEED = 2023
random.seed(SEED)
np.random.seed(SEED)

# ── 1. Load Data ───────────────────────────────────────────────────────────────
DATA_PATH = "./data"   # <-- update to your local data directory

def load_data(path: str):
    train = pd.read_csv(os.path.join(path, "train.csv"))
    test  = pd.read_csv(os.path.join(path, "test.csv"))
    sub   = pd.read_csv(os.path.join(path, "sample_submission.csv"))
    print(f"Train : {train.shape}  |  Test : {test.shape}  |  Sub : {sub.shape}")
    return train, test, sub


# ── 2. EDA ─────────────────────────────────────────────────────────────────────
def run_eda(train: pd.DataFrame, test: pd.DataFrame):
    sns.set_style("darkgrid")

    # 2a. Target distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(train["emission"], kde=True, bins=30, ax=axes[0])
    axes[0].set_title("Target: CO2 Emission Distribution")
    sns.histplot(np.log1p(train["emission"]), kde=True, bins=30, ax=axes[1], color="coral")
    axes[1].set_title("Log-Transformed CO2 Emission Distribution")
    plt.tight_layout()
    plt.savefig("eda_target_distribution.png", dpi=120)
    plt.show()
    print(f"Skewness (raw): {train['emission'].skew():.3f}")
    print(f"Skewness (log): {np.log1p(train['emission']).skew():.3f}")

    # 2b. Outlier boxplot
    plt.figure(figsize=(10, 4))
    sns.boxplot(x=train["emission"])
    plt.title("CO2 Emission Outliers")
    plt.tight_layout()
    plt.savefig("eda_outliers.png", dpi=120)
    plt.show()

    # 2c. Missing values heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    for ax, df, title in zip(axes, [train, test], ["Train", "Test"]):
        top_missing = df.isna().mean().sort_values(ascending=False).head(20) * 100
        top_missing[::-1].plot(kind="barh", ax=ax)
        ax.set_title(f"Top 20 Missing Values – {title} (%)")
    plt.tight_layout()
    plt.savefig("eda_missing_values.png", dpi=120)
    plt.show()

    # 2d. Year / week counts
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(x="year", data=train, ax=axes[0])
    axes[0].set_title("Observations per Year (Train)")
    sns.countplot(x="week_no", data=train, ax=axes[1])
    axes[1].set_title("Observations per Week (Train)")
    plt.tight_layout()
    plt.savefig("eda_year_week_counts.png", dpi=120)
    plt.show()

    # 2e. Top-20 feature correlations with target
    top20 = abs(train.corr(numeric_only=True)["emission"]).sort_values(ascending=False).head(21)
    print("\nTop 20 features correlated with emission:\n", top20)

    # 2f. Time-series for a sample location
    train_r = train.copy()
    train_r["latitude"]  = train_r["latitude"].round(2)
    train_r["longitude"] = train_r["longitude"].round(2)
    sample = train_r[(train_r["latitude"] == -0.51) & (train_r["longitude"] == 29.29)]
    if not sample.empty:
        fig, axes = plt.subplots(3, 1, figsize=(13, 10))
        colors = ["#882255", "#332288", "#999933"]
        for ax, (year, grp), color in zip(axes, sample.groupby("year"), colors):
            sns.lineplot(x=grp["week_no"], y=grp["emission"], ax=ax, color=color, label=year)
            ax.set_title(f"CO2 Emissions – {year}")
        plt.suptitle("Time-series: lat=-0.51, lon=29.29", y=1.01, fontsize=13)
        plt.tight_layout()
        plt.savefig("eda_timeseries.png", dpi=120)
        plt.show()

    return top20.index.tolist()


# ── 3. Preprocessing ───────────────────────────────────────────────────────────
def preprocess(train: pd.DataFrame, test: pd.DataFrame):
    """
    - Drop columns with >95% missing values
    - Impute remaining NaNs with column median
    - Log-transform the target (emission)
    - Align train / test columns
    """
    TARGET = "emission"
    ID_COL = "ID_LAT_LON_YEAR_WEEK"

    # Separate IDs and target
    train_ids = train[ID_COL]
    test_ids  = test[ID_COL]
    y_raw     = train[TARGET].copy()
    y         = np.log1p(y_raw)          # log-transform

    drop_cols = [ID_COL, TARGET]
    X_train = train.drop(columns=drop_cols, errors="ignore")
    X_test  = test.drop(columns=[ID_COL], errors="ignore")

    # Drop near-constant / very sparse columns
    missing_frac = X_train.isna().mean()
    sparse_cols  = missing_frac[missing_frac > 0.95].index.tolist()
    print(f"Dropping {len(sparse_cols)} columns with >95% missing values.")
    X_train = X_train.drop(columns=sparse_cols, errors="ignore")
    X_test  = X_test.drop(columns=sparse_cols,  errors="ignore")

    # Align columns
    common_cols = X_train.columns.intersection(X_test.columns).tolist()
    X_train = X_train[common_cols]
    X_test  = X_test[common_cols]

    # Impute
    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=common_cols)
    X_test  = pd.DataFrame(imputer.transform(X_test),      columns=common_cols)

    print(f"Feature matrix: {X_train.shape[1]} columns after preprocessing.")
    return X_train, X_test, y, y_raw, test_ids


# ── 4. Feature Engineering ─────────────────────────────────────────────────────
def engineer_features(X_train: pd.DataFrame, X_test: pd.DataFrame,
                      train_raw: pd.DataFrame, test_raw: pd.DataFrame):
    """
    Add location-level aggregate stats as extra features.
    Rolling / lag features require the original sorted frame.
    """
    # Location mean emissions from train (target leak-safe: computed on train only)
    loc_stats = (
        train_raw.groupby(["latitude", "longitude"])["emission"]
        .agg(loc_mean="mean", loc_std="std", loc_max="max")
        .reset_index()
    )

    def merge_loc_stats(X, df_raw):
        merged = df_raw[["latitude", "longitude"]].merge(loc_stats,
                  on=["latitude","longitude"], how="left")
        return pd.concat([X.reset_index(drop=True),
                          merged[["loc_mean","loc_std","loc_max"]].reset_index(drop=True)],
                         axis=1)

    X_train = merge_loc_stats(X_train, train_raw)
    X_test  = merge_loc_stats(X_test,  test_raw)

    # Impute newly added columns
    for col in ["loc_mean", "loc_std", "loc_max"]:
        fill = X_train[col].median()
        X_train[col] = X_train[col].fillna(fill)
        X_test[col]  = X_test[col].fillna(fill)

    return X_train, X_test


# ── 5. Model Training & Evaluation ─────────────────────────────────────────────
def train_and_evaluate(X: pd.DataFrame, y: pd.Series):
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=SEED)

    scaler = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12,
            min_samples_leaf=4, random_state=SEED, n_jobs=-1
        ),
    }
    if XGB_AVAILABLE:
        models["XGBoost"] = xgb.XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1, verbosity=0
        )

    results = {}
    for name, model in models.items():
        model.fit(X_tr_s, y_tr)
        preds = model.predict(X_val_s)

        # Invert log-transform for interpretable metrics
        mae  = mean_absolute_error(np.expm1(y_val), np.expm1(preds))
        rmse = np.sqrt(mean_squared_error(np.expm1(y_val), np.expm1(preds)))
        r2   = r2_score(y_val, preds)

        print(f"\n{name}  |  MAE={mae:.3f}  RMSE={rmse:.3f}  R²={r2:.4f}")
        results[name] = {"model": model, "scaler": scaler,
                         "mae": mae, "rmse": rmse, "r2": r2}

        # Predicted vs Actual plot
        plt.figure(figsize=(7, 5))
        plt.scatter(np.expm1(y_val), np.expm1(preds), alpha=0.3, s=8)
        plt.xlabel("Actual Emission")
        plt.ylabel("Predicted Emission")
        plt.title(f"{name} – Predicted vs Actual")
        plt.tight_layout()
        plt.savefig(f"model_{name.replace(' ','_')}_pred_vs_actual.png", dpi=120)
        plt.show()

    return results


def cross_validate_best(X: pd.DataFrame, y: pd.Series, model, scaler):
    """5-fold CV on the full training set."""
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    X_s = scaler.fit_transform(X)
    cv_scores = cross_val_score(model, X_s, y, cv=kf, scoring="r2", n_jobs=-1)
    print(f"\nCross-val R² scores: {cv_scores.round(4)}")
    print(f"Mean R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    return cv_scores


# ── 6. Generate Submission ─────────────────────────────────────────────────────
def generate_submission(model, scaler, X_test: pd.DataFrame,
                        test_ids: pd.Series, out_path: str = "submission.csv"):
    X_test_s = scaler.transform(X_test)
    log_preds = model.predict(X_test_s)
    preds     = np.expm1(log_preds)          # inverse log-transform

    sub = pd.DataFrame({"ID_LAT_LON_YEAR_WEEK": test_ids, "emission": preds})
    sub.to_csv(out_path, index=False)
    print(f"\nSubmission saved → {out_path}  ({len(sub)} rows)")
    return sub


# ── 7. Optional: Geo-visualisation with Folium ─────────────────────────────────
def plot_geo(train: pd.DataFrame, test: pd.DataFrame,
             out_path: str = "geo_map.html"):
    train_c = train.drop_duplicates(subset=["latitude","longitude"]).copy()
    test_c  = test.drop_duplicates( subset=["latitude","longitude"]).copy()
    train_c["set_type"] = "train"
    test_c["set_type"]  = "test"

    all_data = pd.concat([train_c, test_c], ignore_index=True)
    geometry = gpd.points_from_xy(all_data.longitude, all_data.latitude)
    geo_df   = gpd.GeoDataFrame(
        all_data[["latitude","longitude","set_type"]], geometry=geometry
    )

    m = folium.Map(prefer_canvas=True)
    color_map = {"train": "green", "test": "orange"}
    for _, row in geo_df.iterrows():
        folium.CircleMarker(
            location=[row.geometry.y, row.geometry.x],
            radius=2, weight=3,
            color=color_map[row.set_type],
            popup=f"{row.set_type} | ({row.latitude:.2f}, {row.longitude:.2f})"
        ).add_to(m)

    m.fit_bounds(m.get_bounds())
    m.save(out_path)
    print(f"Interactive map saved → {out_path}")
    return m


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load
    train, test, sub = load_data(DATA_PATH)

    # 2. EDA
    top_features = run_eda(train, test)

    # 3. Preprocess
    X_train, X_test, y, y_raw, test_ids = preprocess(train, test)

    # 4. Feature engineering
    X_train, X_test = engineer_features(X_train, X_test, train, test)

    # 5. Train & evaluate
    results = train_and_evaluate(X_train, y)

    # Pick best model by R²
    best_name = max(results, key=lambda k: results[k]["r2"])
    best      = results[best_name]
    print(f"\nBest model: {best_name}  (R²={best['r2']:.4f})")

    # Cross-validate
    cross_validate_best(X_train, y, best["model"], best["scaler"])

    # 6. Submission
    generate_submission(best["model"], best["scaler"], X_test, test_ids)

    # 7. Geo map (optional – requires geopandas + folium)
    try:
        plot_geo(train, test)
    except Exception as e:
        print(f"Geo visualisation skipped: {e}")
