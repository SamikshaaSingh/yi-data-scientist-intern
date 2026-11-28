"""
Exploratory Data Analysis (EDA) module for the cleaned synthetic agribusiness dataset.
Computes univariate, bivariate, multivariate, temporal, regional, correlation, and VIF summaries,
and exports clearly labelled synthetic illustrative charts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "synthetic_agribusiness_cleaned.csv"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
DEFAULT_EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"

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


def _add_synthetic_footer(fig: plt.Figure, note: str = "ILLUSTRATIVE ONLY — SYNTHETIC DATASET (NO OFFICIAL STATISTICS)") -> None:
    fig.text(
        0.5,
        0.01,
        note,
        ha="center",
        va="bottom",
        fontsize=8,
        color="#666666",
        style="italic",
    )


def compute_vif(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) via OLS R^2 on standardized numeric predictors."""
    sub = df[cols].dropna().astype(float)
    x_mat = (sub - sub.mean()) / sub.std(ddof=0).replace(0, 1.0)
    vif_rows = []
    arr = x_mat.to_numpy()
    for idx, col in enumerate(cols):
        y = arr[:, idx]
        x_other = np.delete(arr, idx, axis=1)
        x_design = np.column_stack([np.ones(len(x_other)), x_other])
        beta, *_ = np.linalg.lstsq(x_design, y, rcond=None)
        y_hat = x_design @ beta
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vif = 1.0 / max(1.0 - r2, 1e-6)
        vif_rows.append({"feature": col, "vif": round(vif, 3), "r2_with_others": round(r2, 4)})
    return pd.DataFrame(vif_rows).sort_values("vif", ascending=False).reset_index(drop=True)


def run_eda(
    input_path: Path = DEFAULT_INPUT_PATH,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    eval_dir: Path = DEFAULT_EVAL_DIR,
) -> dict:
    """Run full EDA computations and generate illustrative figures."""
    if not input_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {input_path}. Run data_cleaning.py first.")

    _apply_style()
    charts_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    # Summary tables
    crop_summary = (
        df.groupby(["crop", "season"], as_index=False)
        .agg(
            n_obs=("yield_t_ha", "count"),
            mean_yield_t_ha=("yield_t_ha", "mean"),
            std_yield_t_ha=("yield_t_ha", "std"),
            median_yield_t_ha=("yield_t_ha", "median"),
            mean_rain_mm=("seasonal_rainfall_mm", "mean"),
            mean_price_inr_qtl=("modal_price_inr_qtl", "mean"),
        )
        .round(3)
    )
    crop_summary.to_csv(eval_dir / "eda_crop_summary.csv", index=False)

    district_summary = (
        df.groupby("district", as_index=False)
        .agg(
            n_obs=("yield_t_ha", "count"),
            mean_yield_t_ha=("yield_t_ha", "mean"),
            mean_rain_mm=("seasonal_rainfall_mm", "mean"),
            mean_irrigation_pct=("irrigation_coverage_pct", "mean"),
            mean_soil_oc_pct=("soil_oc_pct", "mean"),
        )
        .round(3)
    )
    district_summary.to_csv(eval_dir / "eda_district_summary.csv", index=False)

    vif_cols = [
        "seasonal_rainfall_mm",
        "avg_temp_c",
        "max_temp_c",
        "soil_ph",
        "soil_oc_pct",
        "soil_n_kg_ha",
        "irrigation_coverage_pct",
        "fertilizer_kg_ha",
    ]
    vif_df = compute_vif(df, vif_cols)
    vif_df.to_csv(eval_dir / "vif_analysis.csv", index=False)

    # 1. Yield Distribution by Crop (Box + Strip)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    order = df.groupby("crop")["yield_t_ha"].median().sort_values(ascending=False).index.tolist()
    sns.boxplot(data=df, x="crop", y="yield_t_ha", order=order, hue="crop", palette=PALETTE, legend=False, width=0.55, ax=ax)
    ax.set_title("Synthetic Crop Yield Distribution Across Major Crops (2012–2025)\n[Illustrative Synthetic Data]")
    ax.set_xlabel("Crop (Cotton measured as seed cotton / kapas)")
    ax.set_ylabel("Yield (tonnes / hectare)")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eda_01_yield_distribution_by_crop.png", dpi=240)
    plt.close(fig)

    # 2. Kharif Rainfall vs Yield (Scatter + Quadratic Fit for Kharif crops)
    kharif = df[df["season"] == "Kharif"].copy()
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for i, crop in enumerate(["Rice", "Cotton", "Soybean", "Tur"]):
        sub = kharif[kharif["crop"] == crop]
        ax.scatter(sub["seasonal_rainfall_mm"], sub["yield_t_ha"], alpha=0.45, s=26, color=PALETTE[i], label=crop)
        xs = np.linspace(sub["seasonal_rainfall_mm"].min(), sub["seasonal_rainfall_mm"].max(), 80)
        coef = np.polyfit(sub["seasonal_rainfall_mm"], sub["yield_t_ha"], deg=2)
        ax.plot(xs, np.polyval(coef, xs), color=PALETTE[i], linewidth=2.0)
    ax.set_title("Kharif Seasonal Rainfall vs. Crop Yield (Non-Linear Moisture Response)\n[Illustrative Synthetic Data]")
    ax.set_xlabel("Seasonal Rainfall (mm)")
    ax.set_ylabel("Crop Yield (tonnes / hectare)")
    ax.legend(title="Kharif Crop", frameon=True)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eda_02_rainfall_vs_yield.png", dpi=240)
    plt.close(fig)

    # 3. Max Temperature vs Yield (Heat Stress Visualization)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i, season in enumerate(["Kharif", "Rabi"]):
        sub = df[df["season"] == season]
        ax.scatter(sub["max_temp_c"], sub["yield_t_ha"], alpha=0.45, s=26, color=PALETTE[i], label=f"{season} Crops")
    ax.axvline(38.0, color="#B71C1C", linestyle="--", linewidth=1.4, label="High Heat-Stress Threshold (38 °C)")
    ax.set_title("Seasonal Maximum Temperature vs. Crop Yield by Season\n[Illustrative Synthetic Data]")
    ax.set_xlabel("Mean Daily Maximum Temperature (°C)")
    ax.set_ylabel("Crop Yield (tonnes / hectare)")
    ax.legend(frameon=True)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eda_03_temp_vs_yield.png", dpi=240)
    plt.close(fig)

    # 4. Market Arrivals vs Modal Price (Soybean & Cotton)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for ax, crop, col in zip(axes, ["Cotton", "Soybean"], [PALETTE[0], PALETTE[1]]):
        sub = df[df["crop"] == crop]
        ax.scatter(sub["market_arrivals_tonnes"] / 1000.0, sub["modal_price_inr_qtl"], alpha=0.55, s=28, color=col)
        m, b = np.polyfit(sub["market_arrivals_tonnes"] / 1000.0, sub["modal_price_inr_qtl"], 1)
        xs = np.linspace((sub["market_arrivals_tonnes"] / 1000.0).min(), (sub["market_arrivals_tonnes"] / 1000.0).max(), 50)
        ax.plot(xs, m * xs + b, color="#C55A11", linewidth=2.0)
        ax.set_title(f"{crop}: Arrivals vs. Price")
        ax.set_xlabel("Seasonal Mandi Arrivals ('000 tonnes)")
        ax.set_ylabel("Modal Price (INR / quintal)")
    fig.suptitle("Supply Volume vs. Wholesale Modal Price Relationship [Illustrative Synthetic Data]", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eda_04_price_vs_arrivals.png", dpi=240)
    plt.close(fig)

    # 5. Correlation Matrix Heatmap
    corr_cols = [
        "yield_t_ha",
        "area_sown_ha",
        "seasonal_rainfall_mm",
        "avg_temp_c",
        "max_temp_c",
        "soil_ph",
        "soil_oc_pct",
        "soil_n_kg_ha",
        "irrigation_coverage_pct",
        "fertilizer_kg_ha",
        "modal_price_inr_qtl",
    ]
    corr_mat = df[corr_cols].corr().round(2)
    fig, ax = plt.subplots(figsize=(10.0, 8.2))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Pearson Correlation Matrix of Key Agronomic & Market Variables\n[Illustrative Synthetic Data]")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eda_05_correlation_heatmap.png", dpi=240)
    plt.close(fig)

    # 6. Temporal Yield Trends & Monsoon Deviation (2012–2025)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.0, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    yr_crop = df.groupby(["year", "crop"], as_index=False)["yield_t_ha"].mean()
    for i, crop in enumerate(["Wheat", "Rice", "Cotton", "Soybean", "Gram", "Tur"]):
        sub = yr_crop[yr_crop["crop"] == crop]
        ax1.plot(sub["year"], sub["yield_t_ha"], marker="o", markersize=4, linewidth=2.0, color=PALETTE[i], label=crop)
    ax1.set_title("Temporal Yield Trajectories and Kharif Monsoon Deviation (2012–2025)\n[Illustrative Synthetic Data]")
    ax1.set_ylabel("Mean Yield (tonnes / ha)")
    ax1.legend(ncol=3, frameon=True, loc="upper left", fontsize=8)

    yr_rain = df[df["season"] == "Kharif"].groupby("year", as_index=False)["rainfall_deviation_pct"].mean()
    bar_colors = ["#2E7D32" if v >= 0 else "#C55A11" for v in yr_rain["rainfall_deviation_pct"]]
    ax2.bar(yr_rain["year"], yr_rain["rainfall_deviation_pct"], color=bar_colors, alpha=0.85)
    ax2.axhline(0, color="#333333", linewidth=0.9)
    ax2.set_ylabel("Rain Dev. (%)")
    ax2.set_xlabel("Agricultural Year")
    ax2.set_xticks(sorted(df["year"].unique()))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eda_06_temporal_yield_trends.png", dpi=240)
    plt.close(fig)

    # 7. District x Crop Mean Yield Heatmap
    pivot = df.pivot_table(index="district", columns="crop", values="yield_t_ha", aggfunc="mean").round(2)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlGn", linewidths=0.5, ax=ax)
    ax.set_title("District × Crop Mean Yield Matrix Across Vidarbha & Comparator Belt\n[Illustrative Synthetic Data]")
    ax.set_xlabel("Crop")
    ax.set_ylabel("District")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _add_synthetic_footer(fig)
    fig.savefig(charts_dir / "eda_07_district_crop_heatmap.png", dpi=240)
    plt.close(fig)

    summary = {
        "n_cleaned_rows": int(len(df)),
        "years_covered": [int(df["year"].min()), int(df["year"].max())],
        "n_districts": int(df["district"].nunique()),
        "n_crops": int(df["crop"].nunique()),
        "overall_mean_yield_t_ha": round(float(df["yield_t_ha"].mean()), 4),
        "overall_median_yield_t_ha": round(float(df["yield_t_ha"].median()), 4),
        "overall_std_yield_t_ha": round(float(df["yield_t_ha"].std()), 4),
        "max_vif_feature": str(vif_df.iloc[0]["feature"]),
        "max_vif_value": float(vif_df.iloc[0]["vif"]),
    }
    with open(eval_dir / "eda_summary_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on cleaned synthetic agribusiness data.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    args = parser.parse_args()

    summary = run_eda(input_path=args.input, charts_dir=args.charts_dir, eval_dir=args.eval_dir)
    print(f"[EDA COMPLETE] Rows={summary['n_cleaned_rows']} | Charts saved to {args.charts_dir}")


if __name__ == "__main__":
    main()
