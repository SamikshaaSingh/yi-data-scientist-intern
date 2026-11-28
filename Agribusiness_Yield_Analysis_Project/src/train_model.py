"""
Time-aware predictive modeling pipeline for synthetic crop yield forecasting (tonnes/ha).
Implements strict target-leakage prevention, causal lag/rolling feature engineering,
baseline persistence forecasting, linear/regularized models, and tree ensembles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "synthetic_agribusiness_cleaned.csv"
DEFAULT_EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"
RANDOM_SEED = 42

# Strictly exclude post-harvest / target-defining columns to prevent data leakage
LEAKAGE_COLUMNS = [
    "record_id",
    "report_date",
    "area_harvested_ha",
    "production_tonnes",
    "modal_price_inr_qtl",
    "market_arrivals_tonnes",
    "data_source_tag",
]

CATEGORICAL_FEATURES = ["district", "crop", "season"]
NUMERIC_FEATURES = [
    "year",
    "area_sown_ha",
    "seasonal_rainfall_mm",
    "rainfall_deviation_pct",
    "avg_temp_c",
    "max_temp_c",
    "min_temp_c",
    "soil_ph",
    "soil_oc_pct",
    "soil_n_kg_ha",
    "soil_p_kg_ha",
    "soil_k_kg_ha",
    "irrigation_coverage_pct",
    "fertilizer_kg_ha",
    "lag1_yield_t_ha",
    "rolling3_yield_t_ha",
    "moisture_thermal_ratio",
    "heat_excess_deg",
    "npk_total_soil_kg_ha",
]


def engineer_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create strictly causal (past-only) lag and rolling features sorted chronologically
    within each (district, crop, season) series, plus domain interactions.
    """
    out = df.sort_values(["district", "crop", "season", "year"]).copy()

    grp = out.groupby(["district", "crop", "season"])["yield_t_ha"]
    out["lag1_yield_t_ha"] = grp.shift(1)
    # Shift by 1 before rolling mean so the current year's yield is never included
    out["rolling3_yield_t_ha"] = grp.transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())

    out["moisture_thermal_ratio"] = out["seasonal_rainfall_mm"] / (out["avg_temp_c"] + 1e-6)
    out["heat_excess_deg"] = np.maximum(0.0, out["max_temp_c"] - 35.0)
    out["npk_total_soil_kg_ha"] = out["soil_n_kg_ha"] + out["soil_p_kg_ha"] + out["soil_k_kg_ha"]

    # Drop the earliest year (2012) where lag1_yield_t_ha is structurally absent
    out = out.dropna(subset=["lag1_yield_t_ha", "rolling3_yield_t_ha"]).reset_index(drop=True)
    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics with zero-guard for MAPE."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    safe_mask = np.abs(y_true) > 1e-6
    mape = float(np.mean(np.abs((y_true[safe_mask] - y_pred[safe_mask]) / y_true[safe_mask])) * 100.0)
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
    }


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def train_and_select_models(
    input_path: Path = DEFAULT_INPUT_PATH,
    eval_dir: Path = DEFAULT_EVAL_DIR,
) -> dict[str, Any]:
    """Run time-aware train/val/test modeling workflow and persist artifacts."""
    if not input_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {input_path}. Run data_cleaning.py first.")

    eval_dir.mkdir(parents=True, exist_ok=True)
    raw_clean = pd.read_csv(input_path)
    df = engineer_causal_features(raw_clean)

    # Time-aware chronological split (no random shuffling across years)
    train_df = df[df["year"] <= 2021].copy()
    val_df = df[(df["year"] >= 2022) & (df["year"] <= 2023)].copy()
    test_df = df[df["year"] >= 2024].copy()

    feature_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    X_train, y_train = train_df[feature_cols], train_df["yield_t_ha"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["yield_t_ha"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["yield_t_ha"].to_numpy()

    # Combine Train+Val chronologically for final refit after hyperparameter selection
    train_val_df = df[df["year"] <= 2023].sort_values("year").copy()
    X_train_val, y_train_val = train_val_df[feature_cols], train_val_df["yield_t_ha"].to_numpy()

    results = []

    # 1. Naive Persistence Baseline (predicts previous year's yield)
    val_base_pred = val_df["lag1_yield_t_ha"].to_numpy()
    test_base_pred = test_df["lag1_yield_t_ha"].to_numpy()
    train_base_pred = train_df["lag1_yield_t_ha"].to_numpy()
    results.append(
        {
            "model": "Persistence Baseline (Lag-1)",
            "val_rmse": compute_metrics(y_val, val_base_pred)["rmse"],
            "train_rmse": compute_metrics(y_train, train_base_pred)["rmse"],
            **{f"test_{k}": v for k, v in compute_metrics(y_test, test_base_pred).items()},
        }
    )

    # Candidate ML Pipelines
    tscv = TimeSeriesSplit(n_splits=4)
    train_sorted = train_df.sort_values("year").reset_index(drop=True)
    X_train_sorted = train_sorted[feature_cols]
    y_train_sorted = train_sorted["yield_t_ha"].to_numpy()

    candidates: dict[str, tuple[Any, dict[str, list[Any]]]] = {
        "Linear Regression": (LinearRegression(), {}),
        "Ridge Regression": (Ridge(random_state=RANDOM_SEED), {"est__alpha": [0.1, 1.0, 5.0, 15.0]}),
        "Lasso Regression": (Lasso(random_state=RANDOM_SEED, max_iter=5000), {"est__alpha": [0.001, 0.005, 0.02, 0.05]}),
        "Decision Tree": (DecisionTreeRegressor(random_state=RANDOM_SEED), {"est__max_depth": [4, 6, 8], "est__min_samples_leaf": [5, 10]}),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1),
            {"est__n_estimators": [150, 250], "est__max_depth": [8, 12, None], "est__min_samples_leaf": [2, 4]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_SEED),
            {"est__n_estimators": [120, 200], "est__learning_rate": [0.05, 0.1], "est__max_depth": [3, 4]},
        ),
        "XGBoost": (
            XGBRegressor(random_state=RANDOM_SEED, n_jobs=1, verbosity=0),
            {"est__n_estimators": [120, 220], "est__learning_rate": [0.05, 0.1], "est__max_depth": [3, 4]},
        ),
    }

    fitted_models: dict[str, Pipeline] = {}
    val_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for name, (estimator, param_grid) in candidates.items():
        pipe = Pipeline([("prep", _build_preprocessor()), ("est", estimator)])
        if param_grid:
            search = GridSearchCV(
                pipe,
                param_grid=param_grid,
                cv=tscv,
                scoring="neg_root_mean_squared_error",
                n_jobs=1,
            )
            search.fit(X_train_sorted, y_train_sorted)
            best_pipe = search.best_estimator_
        else:
            best_pipe = pipe.fit(X_train_sorted, y_train_sorted)

        val_pred = best_pipe.predict(X_val)
        val_metrics = compute_metrics(y_val, val_pred)
        val_predictions[name] = val_pred

        # Refit selected hyperparameter configuration on Train+Val before final Test evaluation
        best_pipe.fit(X_train_val, y_train_val)
        train_val_pred = best_pipe.predict(X_train_val)
        test_pred = best_pipe.predict(X_test)
        train_metrics = compute_metrics(y_train_val, train_val_pred)
        test_metrics = compute_metrics(y_test, test_pred)

        fitted_models[name] = best_pipe
        test_predictions[name] = test_pred

        results.append(
            {
                "model": name,
                "val_rmse": val_metrics["rmse"],
                "train_rmse": train_metrics["rmse"],
                **{f"test_{k}": v for k, v in test_metrics.items()},
            }
        )

    comparison_df = pd.DataFrame(results).sort_values("test_rmse").reset_index(drop=True)
    comparison_df.to_csv(eval_dir / "model_comparison.csv", index=False)

    # Select best ML model based on Validation RMSE (excluding baseline)
    ml_rows = comparison_df[comparison_df["model"] != "Persistence Baseline (Lag-1)"]
    best_model_name = str(ml_rows.sort_values("val_rmse").iloc[0]["model"])
    best_pipe = fitted_models[best_model_name]

    # Save empirical residual quantiles from Validation set (before final refit) for 90% PI
    val_residuals = y_val - val_predictions[best_model_name]
    q_low, q_high = np.quantile(val_residuals, [0.05, 0.95])

    test_out = test_df[["record_id", "district", "crop", "season", "year", "yield_t_ha"]].copy()
    test_out["baseline_pred_t_ha"] = np.round(test_base_pred, 4)
    test_out["predicted_yield_t_ha"] = np.round(test_predictions[best_model_name], 4)
    test_out["residual_t_ha"] = np.round(test_out["yield_t_ha"] - test_out["predicted_yield_t_ha"], 4)
    test_out["pi90_lower_t_ha"] = np.round(np.maximum(0.0, test_out["predicted_yield_t_ha"] + q_low), 4)
    test_out["pi90_upper_t_ha"] = np.round(test_out["predicted_yield_t_ha"] + q_high, 4)
    test_out.to_csv(eval_dir / "test_predictions.csv", index=False)

    # Extract feature importance (plus SHAP for tree-based winner if supported)
    prep = best_pipe.named_steps["prep"]
    est = best_pipe.named_steps["est"]
    ohe_names = list(prep.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
    all_feat_names = NUMERIC_FEATURES + ohe_names

    if hasattr(est, "feature_importances_"):
        importances = est.feature_importances_
    elif hasattr(est, "coef_"):
        importances = np.abs(est.coef_)
    else:
        importances = np.zeros(len(all_feat_names))

    imp_df = pd.DataFrame({"feature": all_feat_names, "importance": np.round(importances, 5)})

    # Compute SHAP mean |SHAP| values if tree model
    try:
        import shap
        X_test_trans = prep.transform(X_test)
        explainer = shap.TreeExplainer(est)
        shap_vals = explainer.shap_values(X_test_trans)
        imp_df["mean_abs_shap"] = np.round(np.mean(np.abs(shap_vals), axis=0), 5)
    except Exception:
        imp_df["mean_abs_shap"] = np.nan

    imp_df = imp_df.sort_values("importance", ascending=False).reset_index(drop=True)
    imp_df.to_csv(eval_dir / "feature_importance.csv", index=False)

    joblib.dump(best_pipe, eval_dir / "best_yield_model.joblib")

    metadata = {
        "best_model_name": best_model_name,
        "train_years": [int(train_df["year"].min()), int(train_df["year"].max())],
        "val_years": [int(val_df["year"].min()), int(val_df["year"].max())],
        "test_years": [int(test_df["year"].min()), int(test_df["year"].max())],
        "n_train_rows": int(len(train_df)),
        "n_val_rows": int(len(val_df)),
        "n_test_rows": int(len(test_df)),
        "pi90_residual_quantiles": [round(float(q_low), 4), round(float(q_high), 4)],
        "excluded_leakage_columns": LEAKAGE_COLUMNS,
    }
    with open(eval_dir / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train time-aware agricultural yield models.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    args = parser.parse_args()

    meta = train_and_select_models(input_path=args.input, eval_dir=args.eval_dir)
    print(f"[MODELING COMPLETE] Best model (Val RMSE): {meta['best_model_name']} | Artifacts -> {args.eval_dir}")


if __name__ == "__main__":
    main()
