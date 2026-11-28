"""
Model evaluation, subgroup error diagnostics, uncertainty interval verification,
and stakeholder visualization module (using clearly labelled synthetic test outputs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train_model import compute_metrics

DEFAULT_EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"

PALETTE = ["#1F4E79", "#2E7D32", "#C55A11", "#6A1B9A", "#00838F", "#8D6E63"]


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def _add_synthetic_footer(fig: plt.Figure) -> None:
    fig.text(
        0.5,
        0.01,
        "ILLUSTRATIVE ONLY — EVALUATED ON SYNTHETIC TEST SPLIT (2024–2025)",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#666666",
        style="italic",
    )


def run_evaluation(
    eval_dir: Path = DEFAULT_EVAL_DIR,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
) -> dict:
    """Compute detailed evaluation summaries and generate diagnostic evaluation plots."""
    preds_path = eval_dir / "test_predictions.csv"
    comp_path = eval_dir / "model_comparison.csv"
    imp_path = eval_dir / "feature_importance.csv"
    meta_path = eval_dir / "training_metadata.json"

    for p in (preds_path, comp_path, imp_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing modeling artifact {p}. Run train_model.py first.")

    _apply_style()
    charts_dir.mkdir(parents=True, exist_ok=True)

    preds = pd.read_csv(preds_path)
    comp = pd.read_csv(comp_path)
    imp = pd.read_csv(imp_path)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    best_name = meta["best_model_name"]
    overall_metrics = compute_metrics(preds["yield_t_ha"].to_numpy(), preds["predicted_yield_t_ha"].to_numpy())
    baseline_metrics = compute_metrics(preds["yield_t_ha"].to_numpy(), preds["baseline_pred_t_ha"].to_numpy())

    # Prediction interval empirical coverage
    inside_pi = (preds["yield_t_ha"] >= preds["pi90_lower_t_ha"]) & (preds["yield_t_ha"] <= preds["pi90_upper_t_ha"])
    pi_coverage_pct = round(float(inside_pi.mean() * 100.0), 2)

    # Subgroup error analysis
    def _group_metrics(group_col: str) -> pd.DataFrame:
        rows = []
        for val, grp in preds.groupby(group_col):
            m = compute_metrics(grp["yield_t_ha"].to_numpy(), grp["predicted_yield_t_ha"].to_numpy())
            rows.append({group_col: val, "n_test": len(grp), **m})
        return pd.DataFrame(rows).sort_values("rmse", ascending=False).reset_index(drop=True)

    err_crop = _group_metrics("crop")
    err_district = _group_metrics("district")
    err_season = _group_metrics("season")
    err_crop.to_csv(eval_dir / "error_by_crop.csv", index=False)
    err_district.to_csv(eval_dir / "error_by_district.csv", index=False)
    err_season.to_csv(eval_dir / "error_by_season.csv", index=False)

    # 1. Model Comparison Bar Chart (Test RMSE & Test R^2)
    comp_sorted = comp.sort_values("test_rmse", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    colors = ["#1F4E79" if m == best_name else ("#888888" if "Baseline" in m else "#5B9BD5") for m in comp_sorted["model"]]
    axes[0].barh(comp_sorted["model"], comp_sorted["test_rmse"], color=colors)
    axes[0].set_xlabel("Test RMSE (tonnes / ha) — Lower is Better")
    axes[0].set_title("Test RMSE Comparison")
    axes[0].invert_yaxis()

    axes[1].barh(comp_sorted["model"], comp_sorted["test_r2"], color=colors)
    axes[1].set_xlabel("Test R² — Higher is Better")
    axes[1].set_title("Test Coefficient of Determination (R²)")
    axes[1].set_xlim(0, 1.05)
    axes[1].invert_yaxis()

    fig.suptitle("Model Performance Benchmark on Synthetic Test Split (2024–2025)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eval_01_model_comparison.png", dpi=240)
    plt.close(fig)

    # 2. Actual vs Predicted Yield
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    crops = sorted(preds["crop"].unique())
    for i, c in enumerate(crops):
        sub = preds[preds["crop"] == c]
        ax.scatter(sub["yield_t_ha"], sub["predicted_yield_t_ha"], alpha=0.8, s=42, color=PALETTE[i % len(PALETTE)], label=c)
    lim_min = min(preds["yield_t_ha"].min(), preds["predicted_yield_t_ha"].min()) * 0.9
    lim_max = max(preds["yield_t_ha"].max(), preds["predicted_yield_t_ha"].max()) * 1.05
    ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", linewidth=1.4, label="Ideal 1:1 Identity Line")
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_title(
        f"Actual vs. Predicted Crop Yield — {best_name}\n"
        f"(Test R² = {overall_metrics['r2']:.3f}, RMSE = {overall_metrics['rmse']:.3f} t/ha | Illustrative Synthetic Test Split)",
        fontsize=11,
    )
    ax.set_xlabel("Actual Synthetic Yield (tonnes / hectare)")
    ax.set_ylabel("Predicted Yield (tonnes / hectare)")
    ax.legend(ncol=2, frameon=True, fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eval_02_actual_vs_predicted.png", dpi=240)
    plt.close(fig)

    # 3. Residual Diagnostics (Histogram + Residuals vs Predicted)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    sns.histplot(preds["residual_t_ha"], bins=18, kde=True, color="#1F4E79", ax=axes[0])
    axes[0].axvline(0.0, color="#B71C1C", linestyle="--", linewidth=1.3)
    axes[0].set_title("Residual Distribution (Actual − Predicted)")
    axes[0].set_xlabel("Residual (tonnes / ha)")
    axes[0].set_ylabel("Frequency")

    axes[1].scatter(preds["predicted_yield_t_ha"], preds["residual_t_ha"], alpha=0.75, s=36, color="#2E7D32")
    axes[1].axhline(0.0, color="#B71C1C", linestyle="--", linewidth=1.3)
    axes[1].set_title("Residuals vs. Predicted Yield")
    axes[1].set_xlabel("Predicted Yield (tonnes / ha)")
    axes[1].set_ylabel("Residual (tonnes / ha)")

    fig.suptitle(f"Residual Diagnostic Plots — {best_name} [Illustrative Synthetic Data]", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eval_03_residual_diagnostics.png", dpi=240)
    plt.close(fig)

    # 4. Feature Importance / Mean |SHAP|
    metric_col = "mean_abs_shap" if imp["mean_abs_shap"].notna().all() else "importance"
    top_imp = imp.sort_values(metric_col, ascending=False).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    xlabel = "Mean |SHAP Value| (tonnes / ha impact)" if metric_col == "mean_abs_shap" else "Relative Feature Importance"
    ax.barh(top_imp["feature"], top_imp[metric_col], color="#1F4E79")
    ax.set_title(f"Top Feature Drivers of Crop Yield Predictions — {best_name}\n[Illustrative Synthetic Data]")
    ax.set_xlabel(xlabel)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eval_04_feature_importance.png", dpi=240)
    plt.close(fig)

    # 5. Subgroup Error Comparison (Crop & District RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    axes[0].bar(err_crop["crop"], err_crop["rmse"], color="#2E7D32", alpha=0.88)
    axes[0].set_title("Test RMSE by Crop")
    axes[0].set_ylabel("RMSE (tonnes / ha)")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(err_district["district"], err_district["rmse"], color="#C55A11", alpha=0.88)
    axes[1].set_title("Test RMSE by District")
    axes[1].set_ylabel("RMSE (tonnes / ha)")
    axes[1].tick_params(axis="x", rotation=30)

    fig.suptitle(f"Regional and Crop-Wise Error Breakdown — {best_name} [Illustrative Synthetic Data]", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eval_05_error_by_crop_district.png", dpi=240)
    plt.close(fig)

    summary = {
        "best_model": best_name,
        "overall_test_metrics": overall_metrics,
        "baseline_test_metrics": baseline_metrics,
        "rmse_reduction_vs_baseline_pct": round(
            (baseline_metrics["rmse"] - overall_metrics["rmse"]) / baseline_metrics["rmse"] * 100.0, 2
        ),
        "pi90_empirical_coverage_pct": pi_coverage_pct,
        "mean_residual_t_ha": round(float(preds["residual_t_ha"].mean()), 4),
        "std_residual_t_ha": round(float(preds["residual_t_ha"].std()), 4),
    }
    with open(eval_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained agricultural yield model.")
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    args = parser.parse_args()

    summary = run_evaluation(eval_dir=args.eval_dir, charts_dir=args.charts_dir)
    print(
        f"[EVALUATION COMPLETE] Best={summary['best_model']} | "
        f"Test RMSE={summary['overall_test_metrics']['rmse']} | "
        f"Test R2={summary['overall_test_metrics']['r2']} | "
        f"90% PI Coverage={summary['pi90_empirical_coverage_pct']}%"
    )


if __name__ == "__main__":
    main()
