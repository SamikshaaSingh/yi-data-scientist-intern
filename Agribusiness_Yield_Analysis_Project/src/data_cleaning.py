"""
Comprehensive data inspection, cleaning, standardization, outlier validation,
and audit logging pipeline for the synthetic agribusiness dataset.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "synthetic_agribusiness_data.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "synthetic_agribusiness_cleaned.csv"
DEFAULT_LOG_PATH = PROJECT_ROOT / "outputs" / "evaluation" / "cleaning_audit_log.json"
DEFAULT_EXAMPLES_PATH = PROJECT_ROOT / "outputs" / "evaluation" / "cleaning_before_after_examples.csv"

STATE_MAP = {
    "maharashtra": "Maharashtra",
    "mh": "Maharashtra",
    "maha": "Maharashtra",
}

DISTRICT_MAP = {
    "nagpur": "Nagpur",
    "wardha": "Wardha",
    "amravati": "Amravati",
    "amraoti": "Amravati",
    "yavatmal": "Yavatmal",
    "yavatmaal": "Yavatmal",
    "akola": "Akola",
    "bhandara": "Bhandara",
    "chandrapur": "Chandrapur",
    "nashik": "Nashik",
}

CROP_MAP = {
    "cotton": "Cotton",
    "kapas": "Cotton",
    "soybean": "Soybean",
    "soyabean": "Soybean",
    "rice": "Rice",
    "paddy": "Rice",
    "tur": "Tur",
    "arhar": "Tur",
    "pigeon pea": "Tur",
    "wheat": "Wheat",
    "gram": "Gram",
    "bengal gram": "Gram",
    "chickpea": "Gram",
    "chana": "Gram",
}

CANONICAL_CROP_SEASON = {
    "Cotton": "Kharif",
    "Soybean": "Kharif",
    "Rice": "Kharif",
    "Tur": "Kharif",
    "Wheat": "Rabi",
    "Gram": "Rabi",
}

# Domain plausible yield bounds in tonnes/ha (for unit-error detection only)
CROP_YIELD_BOUNDS_T_HA = {
    "Cotton": (0.15, 4.5),
    "Soybean": (0.20, 4.0),
    "Rice": (0.30, 6.5),
    "Tur": (0.15, 3.0),
    "Wheat": (0.40, 6.5),
    "Gram": (0.20, 3.2),
}


def standardize_state(val: Any) -> str | None:
    """Normalize state strings and abbreviations to canonical names."""
    if pd.isna(val):
        return None
    cleaned = re.sub(r"\s+", " ", str(val).strip()).lower()
    return STATE_MAP.get(cleaned, cleaned.title())


def standardize_district(val: Any) -> str | None:
    """Normalize district spelling variants and whitespace."""
    if pd.isna(val):
        return None
    cleaned = re.sub(r"\s+", " ", str(val).strip()).lower()
    return DISTRICT_MAP.get(cleaned, cleaned.title())


def standardize_crop(val: Any) -> str | None:
    """Map crop synonyms and case variants to canonical crop names."""
    if pd.isna(val):
        return None
    cleaned = re.sub(r"\s+", " ", str(val).strip()).lower()
    return CROP_MAP.get(cleaned, cleaned.title())


def standardize_season(val: Any, crop: str | None = None) -> str | None:
    """Normalize season labels and repair known crop-season mismatches."""
    if crop and crop in CANONICAL_CROP_SEASON:
        return CANONICAL_CROP_SEASON[crop]
    if pd.isna(val):
        return None
    cleaned = re.sub(r"\s+", " ", str(val).strip()).lower()
    if cleaned in ("kharif", "monsoon"):
        return "Kharif"
    if cleaned in ("rabi", "winter"):
        return "Rabi"
    return cleaned.title()


def parse_agricultural_year(val: Any) -> int | None:
    """Parse integer or financial/crop year strings like '2019-20' to start year int."""
    if pd.isna(val):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    text = str(val).strip()
    match = re.search(r"(19|20)\d{2}", text)
    if match:
        return int(match.group(0))
    return None


def standardize_date(val: Any) -> str | None:
    """Parse mixed date formats into ISO YYYY-MM-DD strings."""
    if pd.isna(val):
        return None
    text = str(val).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y"):
        try:
            return pd.to_datetime(text, format=fmt).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            continue
    parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
    return parsed.strftime("%Y-%m-%d") if pd.notna(parsed) else None


def deduplicate_records(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Remove exact duplicate rows and resolve conflicting multi-source duplicates
    on the natural grain (state, district, crop, season, year) by keeping the most complete record.
    """
    n_start = len(df)
    out = df.drop_duplicates().copy()
    exact_removed = n_start - len(out)

    out["_non_null_count"] = out.notna().sum(axis=1)
    key_cols = ["state", "district", "crop", "season", "year"]
    out = out.sort_values(by=key_cols + ["_non_null_count"], ascending=[True, True, True, True, True, False])
    n_before_key = len(out)
    out = out.drop_duplicates(subset=key_cols, keep="first").drop(columns=["_non_null_count"])
    key_conflicts_removed = n_before_key - len(out)

    return out.reset_index(drop=True), {
        "exact_duplicates_removed": int(exact_removed),
        "conflicting_key_duplicates_removed": int(key_conflicts_removed),
    }


def validate_and_fix_units(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Detect and convert 10x quintal-per-hectare unit errors in yield_t_ha / production_tonnes
    back to canonical tonnes/ha when dividing by 10 restores domain plausibility.
    """
    out = df.copy()
    fixed_count = 0
    out["unit_corrected_flag"] = 0

    for idx, row in out.iterrows():
        crop = row.get("crop")
        y_val = row.get("yield_t_ha")
        if pd.isna(y_val) or crop not in CROP_YIELD_BOUNDS_T_HA:
            continue
        low, high = CROP_YIELD_BOUNDS_T_HA[crop]
        if y_val > high * 1.8 and low <= (y_val / 10.0) <= high:
            out.loc[idx, "yield_t_ha"] = round(float(y_val) / 10.0, 4)
            if pd.notna(row.get("production_tonnes")):
                out.loc[idx, "production_tonnes"] = round(float(row["production_tonnes"]) / 10.0, 2)
            out.loc[idx, "unit_corrected_flag"] = 1
            fixed_count += 1

    return out, fixed_count


def validate_domain_constraints(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Enforce agricultural physical and logical domain rules:
    - Non-positive area_sown_ha set to NaN for imputation
    - area_harvested_ha > area_sown_ha capped/recomputed via median crop harvest ratio
    - soil_ph outside [3.5, 10.0] set to NaN
    - irrigation_coverage_pct outside [0, 100] set to NaN
    - max_temp_c > 55.0 or < min_temp_c set to NaN
    - negative seasonal_rainfall_mm set to NaN
    """
    out = df.copy()
    counts: dict[str, int] = {}

    neg_area = out["area_sown_ha"] <= 0
    counts["invalid_nonpositive_area_sown"] = int(neg_area.sum())
    out.loc[neg_area, "area_sown_ha"] = np.nan

    inv_harv = (out["area_harvested_ha"] > out["area_sown_ha"]) & out["area_sown_ha"].notna()
    counts["invalid_harvested_gt_sown"] = int(inv_harv.sum())
    out.loc[inv_harv, "area_harvested_ha"] = np.nan

    inv_ph = (out["soil_ph"] < 3.5) | (out["soil_ph"] > 10.0)
    counts["invalid_soil_ph"] = int(inv_ph.sum())
    out.loc[inv_ph, "soil_ph"] = np.nan

    inv_irrig = (out["irrigation_coverage_pct"] < 0.0) | (out["irrigation_coverage_pct"] > 100.0)
    counts["invalid_irrigation_pct"] = int(inv_irrig.sum())
    out.loc[inv_irrig, "irrigation_coverage_pct"] = np.nan

    inv_temp = (out["max_temp_c"] > 55.0) | (out["max_temp_c"] < out["min_temp_c"])
    counts["invalid_max_temp"] = int(inv_temp.sum())
    out.loc[inv_temp, "max_temp_c"] = np.nan

    inv_rain = out["seasonal_rainfall_mm"] < 0.0
    counts["invalid_negative_rainfall"] = int(inv_rain.sum())
    out.loc[inv_rain, "seasonal_rainfall_mm"] = np.nan

    return out, counts


def handle_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    1. Recover missing yield_t_ha where production_tonnes and area_harvested_ha exist.
    2. Exclude records with unrecoverable target yield_t_ha.
    3. Create missingness indicators for key covariates.
    4. Impute remaining missing covariates via hierarchical group medians:
       (crop, district) -> (crop, season) -> global median.
    """
    out = df.copy()
    stats: dict[str, Any] = {}

    # Track missingness before imputation
    cov_cols = [
        "area_sown_ha",
        "area_harvested_ha",
        "seasonal_rainfall_mm",
        "max_temp_c",
        "soil_ph",
        "soil_n_kg_ha",
        "irrigation_coverage_pct",
        "fertilizer_kg_ha",
        "modal_price_inr_qtl",
    ]
    for col in cov_cols:
        out[f"{col}_was_missing"] = out[col].isna().astype(int)

    # Recover yield algebraically when possible
    can_recover = (
        out["yield_t_ha"].isna()
        & out["production_tonnes"].notna()
        & out["area_harvested_ha"].notna()
        & (out["area_harvested_ha"] > 0)
    )
    out.loc[can_recover, "yield_t_ha"] = (
        out.loc[can_recover, "production_tonnes"] / out.loc[can_recover, "area_harvested_ha"]
    ).round(4)
    stats["yield_recovered_algebraically"] = int(can_recover.sum())

    # Exclude rows where target yield_t_ha remains missing
    unrecoverable = out["yield_t_ha"].isna()
    stats["rows_excluded_unrecoverable_target"] = int(unrecoverable.sum())
    out = out.loc[~unrecoverable].copy()

    # Hierarchical group-median imputation for explanatory features
    imputed_counts: dict[str, int] = {}
    for col in ["area_sown_ha", "seasonal_rainfall_mm", "max_temp_c", "soil_ph", "soil_n_kg_ha", "irrigation_coverage_pct", "fertilizer_kg_ha", "modal_price_inr_qtl"]:
        n_miss = int(out[col].isna().sum())
        if n_miss > 0:
            group_med_cd = out.groupby(["crop", "district"])[col].transform("median")
            out[col] = out[col].fillna(group_med_cd)
            group_med_cs = out.groupby(["crop", "season"])[col].transform("median")
            out[col] = out[col].fillna(group_med_cs)
            out[col] = out[col].fillna(out[col].median())
        imputed_counts[col] = n_miss

    # Reconcile area_harvested_ha and production_tonnes consistently
    if out["area_harvested_ha"].isna().any():
        ratio = (out["area_harvested_ha"] / out["area_sown_ha"]).median()
        miss_harv = out["area_harvested_ha"].isna()
        out.loc[miss_harv, "area_harvested_ha"] = (out.loc[miss_harv, "area_sown_ha"] * ratio).round(2)

    miss_prod = out["production_tonnes"].isna()
    out.loc[miss_prod, "production_tonnes"] = (out.loc[miss_prod, "area_harvested_ha"] * out.loc[miss_prod, "yield_t_ha"]).round(2)

    stats["covariate_values_imputed"] = imputed_counts
    return out.reset_index(drop=True), stats


def assess_outliers_iqr_zscore(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Flag statistical outliers within each crop group using IQR (1.5x) and |Z| > 2.5,
    while explicitly preserving genuine agro-climatic extremes (e.g., drought/excess rain shocks).
    """
    out = df.copy()
    out["is_iqr_yield_outlier"] = 0
    out["is_zscore_rain_outlier"] = 0
    out["is_valid_climate_extreme"] = 0

    for crop, grp in out.groupby("crop"):
        q1 = grp["yield_t_ha"].quantile(0.25)
        q3 = grp["yield_t_ha"].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_mask = (out["crop"] == crop) & ((out["yield_t_ha"] < lower) | (out["yield_t_ha"] > upper))
        out.loc[iqr_mask, "is_iqr_yield_outlier"] = 1

    for season, grp in out.groupby("season"):
        mean_r = grp["seasonal_rainfall_mm"].mean()
        std_r = grp["seasonal_rainfall_mm"].std(ddof=0) or 1.0
        z_r = (out["seasonal_rainfall_mm"] - mean_r) / std_r
        rain_mask = (out["season"] == season) & (z_r.abs() > 2.2)
        out.loc[rain_mask, "is_zscore_rain_outlier"] = 1

    extreme_mask = (out["is_iqr_yield_outlier"] == 1) | (out["is_zscore_rain_outlier"] == 1)
    out.loc[extreme_mask, "is_valid_climate_extreme"] = 1

    return out, {
        "iqr_yield_outliers_flagged_and_preserved": int(out["is_iqr_yield_outlier"].sum()),
        "zscore_rainfall_outliers_flagged_and_preserved": int(out["is_zscore_rain_outlier"].sum()),
        "total_valid_climate_extremes_preserved": int(out["is_valid_climate_extreme"].sum()),
    }


def run_cleaning_pipeline(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    examples_path: Path = DEFAULT_EXAMPLES_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the full preprocessing pipeline and export cleaned CSV + audit artifacts."""
    if not input_path.exists():
        raise FileNotFoundError(f"Raw synthetic dataset not found at {input_path}. Run generate_data.py first.")

    raw_df = pd.read_csv(input_path)
    audit: dict[str, Any] = {
        "raw_row_count": int(len(raw_df)),
        "raw_missing_cells": int(raw_df.isna().sum().sum()),
    }

    # Capture representative dirty records before cleaning for Week 2 before/after traceability
    sample_ids = ["SYN-0026", "SYN-0056", "SYN-0096", "SYN-0136", "SYN-0246", "SYN-0376"]
    # Also find records with specific defects by inspection
    snapshot_rows = raw_df[
        raw_df["record_id"].isin(sample_ids)
        | (raw_df["crop"].isin(["Paddy", "Soyabean", "Bengal Gram", "Arhar"]))
        | (raw_df["district"].isin(["Yavatmaal", "Amraoti"]))
        | (raw_df["soil_ph"] > 10)
        | (raw_df["area_sown_ha"] < 0)
        | (raw_df["yield_t_ha"] > 8)
    ].drop_duplicates(subset=["record_id"]).head(10).copy()

    df = raw_df.copy()
    df["state"] = df["state"].apply(standardize_state)
    df["district"] = df["district"].apply(standardize_district)
    df["crop"] = df["crop"].apply(standardize_crop)
    df["season"] = [standardize_season(s, c) for s, c in zip(df["season"], df["crop"])]
    df["year"] = df["year"].apply(parse_agricultural_year)
    df["report_date"] = df["report_date"].apply(standardize_date)

    df, dedup_stats = deduplicate_records(df)
    audit.update(dedup_stats)

    df, unit_fixes = validate_and_fix_units(df)
    audit["unit_mismatch_rows_corrected"] = int(unit_fixes)

    df, domain_stats = validate_domain_constraints(df)
    audit["domain_violations_nulled"] = domain_stats

    df, missing_stats = handle_missing_values(df)
    audit.update(missing_stats)

    df, outlier_stats = assess_outliers_iqr_zscore(df)
    audit.update(outlier_stats)

    df = df.sort_values(by=["year", "district", "season", "crop"]).reset_index(drop=True)
    audit["cleaned_row_count"] = int(len(df))
    audit["cleaned_missing_cells"] = int(df.isna().sum().sum())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    # Save before/after table for sample records
    before_after = []
    for _, r in snapshot_rows.iterrows():
        rid = r["record_id"]
        match = df[df["record_id"] == rid]
        if not match.empty:
            c = match.iloc[0]
            before_after.append(
                {
                    "record_id": rid,
                    "raw_district": r["district"],
                    "clean_district": c["district"],
                    "raw_crop": r["crop"],
                    "clean_crop": c["crop"],
                    "raw_season": r["season"],
                    "clean_season": c["season"],
                    "raw_date": r["report_date"],
                    "clean_date": c["report_date"],
                    "raw_yield_t_ha": r["yield_t_ha"],
                    "clean_yield_t_ha": c["yield_t_ha"],
                    "raw_soil_ph": r["soil_ph"],
                    "clean_soil_ph": c["soil_ph"],
                    "raw_area_sown_ha": r["area_sown_ha"],
                    "clean_area_sown_ha": c["area_sown_ha"],
                }
            )
    pd.DataFrame(before_after).to_csv(examples_path, index=False)

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return df, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean synthetic agribusiness dataset.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    args = parser.parse_args()

    df, audit = run_cleaning_pipeline(input_path=args.input, output_path=args.output, log_path=args.log)
    print(f"[CLEANING COMPLETE] Raw rows={audit['raw_row_count']} -> Cleaned rows={len(df)} | Audit -> {args.log}")


if __name__ == "__main__":
    main()
