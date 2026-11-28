"""Unit tests for the agricultural data cleaning and preprocessing pipeline."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import (
    deduplicate_records,
    handle_missing_values,
    parse_agricultural_year,
    run_cleaning_pipeline,
    standardize_crop,
    standardize_date,
    standardize_district,
    standardize_season,
    standardize_state,
    validate_and_fix_units,
    validate_domain_constraints,
)
from src.generate_data import generate_synthetic_dataset


def test_categorical_standardization() -> None:
    assert standardize_state("MH") == "Maharashtra"
    assert standardize_state(" maharashtra ") == "Maharashtra"
    assert standardize_district("Yavatmaal") == "Yavatmal"
    assert standardize_district("Amraoti") == "Amravati"
    assert standardize_crop("Paddy") == "Rice"
    assert standardize_crop("Soyabean") == "Soybean"
    assert standardize_crop("Bengal Gram") == "Gram"
    assert standardize_season("KHARIF", crop="Wheat") == "Rabi"
    assert standardize_season("monsoon") == "Kharif"


def test_date_and_year_parsing() -> None:
    assert parse_agricultural_year("2019-20") == 2019
    assert parse_agricultural_year(2022) == 2022
    assert standardize_date("15/11/2021") == "2021-11-15"
    assert standardize_date("11-15-2021") == "2021-11-15"
    assert standardize_date("2021-11-15") == "2021-11-15"


def test_unit_fix_and_domain_validation() -> None:
    df = pd.DataFrame(
        [
            {
                "record_id": "T1",
                "state": "Maharashtra",
                "district": "Nagpur",
                "crop": "Cotton",
                "season": "Kharif",
                "year": 2020,
                "area_sown_ha": -100.0,
                "area_harvested_ha": 500.0,
                "production_tonnes": 6500.0,
                "yield_t_ha": 14.5,  # quintals/ha spike -> should divide by 10 to 1.45
                "soil_ph": 19.2,
                "irrigation_coverage_pct": 115.0,
                "max_temp_c": 78.0,
                "min_temp_c": 24.0,
                "seasonal_rainfall_mm": -10.0,
            }
        ]
    )
    fixed_units, n_units = validate_and_fix_units(df)
    assert n_units == 1
    assert np.isclose(fixed_units.loc[0, "yield_t_ha"], 1.45)

    checked, counts = validate_domain_constraints(fixed_units)
    assert counts["invalid_nonpositive_area_sown"] == 1
    assert counts["invalid_soil_ph"] == 1
    assert counts["invalid_irrigation_pct"] == 1
    assert counts["invalid_max_temp"] == 1
    assert counts["invalid_negative_rainfall"] == 1
    assert pd.isna(checked.loc[0, "soil_ph"])


def test_deduplication_keeps_most_complete() -> None:
    df = pd.DataFrame(
        [
            {"record_id": "A", "state": "Maharashtra", "district": "Nagpur", "crop": "Soybean", "season": "Kharif", "year": 2021, "soil_ph": np.nan},
            {"record_id": "B", "state": "Maharashtra", "district": "Nagpur", "crop": "Soybean", "season": "Kharif", "year": 2021, "soil_ph": 7.4},
            {"record_id": "B", "state": "Maharashtra", "district": "Nagpur", "crop": "Soybean", "season": "Kharif", "year": 2021, "soil_ph": 7.4},
        ]
    )
    deduped, stats = deduplicate_records(df)
    assert len(deduped) == 1
    assert stats["exact_duplicates_removed"] == 1
    assert stats["conflicting_key_duplicates_removed"] == 1
    assert deduped.loc[0, "soil_ph"] == 7.4


def test_missing_value_recovery_and_exclusion() -> None:
    df = pd.DataFrame(
        [
            {
                "record_id": "R1",
                "state": "Maharashtra",
                "district": "Nagpur",
                "crop": "Wheat",
                "season": "Rabi",
                "year": 2021,
                "area_sown_ha": 1000.0,
                "area_harvested_ha": 950.0,
                "production_tonnes": 2375.0,
                "yield_t_ha": np.nan,  # recoverable = 2.5
                "seasonal_rainfall_mm": 80.0,
                "max_temp_c": 32.0,
                "soil_ph": 7.5,
                "soil_n_kg_ha": 240.0,
                "irrigation_coverage_pct": 60.0,
                "fertilizer_kg_ha": 140.0,
                "modal_price_inr_qtl": 2400.0,
            },
            {
                "record_id": "R2",
                "state": "Maharashtra",
                "district": "Nagpur",
                "crop": "Wheat",
                "season": "Rabi",
                "year": 2022,
                "area_sown_ha": 1000.0,
                "area_harvested_ha": 950.0,
                "production_tonnes": np.nan,
                "yield_t_ha": np.nan,  # unrecoverable -> excluded
                "seasonal_rainfall_mm": np.nan,
                "max_temp_c": 33.0,
                "soil_ph": 7.5,
                "soil_n_kg_ha": 240.0,
                "irrigation_coverage_pct": 60.0,
                "fertilizer_kg_ha": 140.0,
                "modal_price_inr_qtl": 2400.0,
            },
        ]
    )
    cleaned, stats = handle_missing_values(df)
    assert stats["yield_recovered_algebraically"] == 1
    assert stats["rows_excluded_unrecoverable_target"] == 1
    assert len(cleaned) == 1
    assert np.isclose(cleaned.loc[0, "yield_t_ha"], 2.5)


def test_end_to_end_pipeline(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw.csv"
    clean_csv = tmp_path / "clean.csv"
    audit_json = tmp_path / "audit.json"
    examples_csv = tmp_path / "examples.csv"

    generate_synthetic_dataset(output_path=raw_csv, seed=42)
    cleaned, audit = run_cleaning_pipeline(
        input_path=raw_csv,
        output_path=clean_csv,
        log_path=audit_json,
        examples_path=examples_csv,
    )
    assert clean_csv.exists()
    assert audit_json.exists()
    assert cleaned.isna().sum().sum() == 0
    assert audit["total_valid_climate_extremes_preserved"] > 0
    assert set(cleaned["crop"].unique()) == {"Cotton", "Soybean", "Rice", "Tur", "Wheat", "Gram"}
