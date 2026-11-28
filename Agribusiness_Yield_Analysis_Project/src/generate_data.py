"""
Generate a reproducible, clearly labelled SYNTHETIC Indian agribusiness dataset
modeled on Maharashtra (with focus on Nagpur and Vidarbha districts).

DISCLAIMER: All figures in the generated dataset are 100% synthetic and exist
solely to demonstrate data cleaning, exploratory data analysis, predictive
modeling, and evaluation workflows. They do NOT represent actual official
statistics from DES, IMD, AGMARKNET, or any government agency.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "synthetic_agribusiness_data.csv"

DISTRICTS = {
    "Nagpur": {"rain_mult": 1.02, "temp_offset": 0.4, "irrig_base": 36.0, "soil_ph": 7.6, "soil_oc": 0.56, "yield_mult": 1.03},
    "Wardha": {"rain_mult": 0.95, "temp_offset": 0.6, "irrig_base": 24.0, "soil_ph": 7.8, "soil_oc": 0.52, "yield_mult": 0.98},
    "Amravati": {"rain_mult": 0.88, "temp_offset": 0.7, "irrig_base": 22.0, "soil_ph": 7.9, "soil_oc": 0.50, "yield_mult": 0.96},
    "Yavatmal": {"rain_mult": 0.91, "temp_offset": 0.8, "irrig_base": 19.0, "soil_ph": 7.9, "soil_oc": 0.49, "yield_mult": 0.93},
    "Akola": {"rain_mult": 0.82, "temp_offset": 1.0, "irrig_base": 20.0, "soil_ph": 8.0, "soil_oc": 0.47, "yield_mult": 0.92},
    "Bhandara": {"rain_mult": 1.24, "temp_offset": -0.3, "irrig_base": 52.0, "soil_ph": 6.6, "soil_oc": 0.68, "yield_mult": 1.06},
    "Chandrapur": {"rain_mult": 1.15, "temp_offset": 0.2, "irrig_base": 34.0, "soil_ph": 7.1, "soil_oc": 0.60, "yield_mult": 1.00},
    "Nashik": {"rain_mult": 0.94, "temp_offset": -1.1, "irrig_base": 58.0, "soil_ph": 7.4, "soil_oc": 0.64, "yield_mult": 1.12},
}

CROPS = {
    # Note: Cotton synthetic yield represents seed cotton (kapas) in tonnes/ha.
    "Cotton": {
        "season": "Kharif",
        "base_yield": 1.38,
        "opt_rain": 860.0,
        "rain_sigma": 260.0,
        "heat_thr": 38.5,
        "base_area_ha": 145000.0,
        "base_fert": 135.0,
        "base_price": 6350.0,
    },
    "Soybean": {
        "season": "Kharif",
        "base_yield": 1.28,
        "opt_rain": 830.0,
        "rain_sigma": 230.0,
        "heat_thr": 36.8,
        "base_area_ha": 175000.0,
        "base_fert": 95.0,
        "base_price": 4450.0,
    },
    "Rice": {
        "season": "Kharif",
        "base_yield": 2.35,
        "opt_rain": 1150.0,
        "rain_sigma": 310.0,
        "heat_thr": 37.2,
        "base_area_ha": 85000.0,
        "base_fert": 125.0,
        "base_price": 2250.0,
    },
    "Tur": {
        "season": "Kharif",
        "base_yield": 0.96,
        "opt_rain": 790.0,
        "rain_sigma": 250.0,
        "heat_thr": 38.2,
        "base_area_ha": 62000.0,
        "base_fert": 68.0,
        "base_price": 7150.0,
    },
    "Wheat": {
        "season": "Rabi",
        "base_yield": 2.48,
        "opt_rain": 95.0,
        "rain_sigma": 55.0,
        "heat_thr": 33.8,
        "base_area_ha": 52000.0,
        "base_fert": 145.0,
        "base_price": 2380.0,
    },
    "Gram": {
        "season": "Rabi",
        "base_yield": 1.08,
        "opt_rain": 75.0,
        "rain_sigma": 48.0,
        "heat_thr": 34.5,
        "base_area_ha": 78000.0,
        "base_fert": 62.0,
        "base_price": 5350.0,
    },
}

YEARS = list(range(2012, 2026))


def _generate_clean_panel(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create the base synthetic district-crop-season-year panel dataset."""
    rng = np.random.default_rng(seed)
    rows = []

    # Macro yearly monsoon anomaly shocks (synthetic)
    yearly_monsoon_shock = {
        yr: float(rng.normal(0.0, 0.11)) for yr in YEARS
    }
    yearly_monsoon_shock[2014] = -0.27  # Synthetic drought stress year
    yearly_monsoon_shock[2015] = -0.22  # Synthetic consecutive moisture deficit
    yearly_monsoon_shock[2020] = 0.18   # Synthetic excess monsoon year
    yearly_monsoon_shock[2022] = 0.14   # Synthetic wet monsoon year

    record_idx = 1
    for year in YEARS:
        tech_trend = (year - 2012) * 0.011
        price_inflation = 1.0 + (year - 2012) * 0.032

        for district, d_cfg in DISTRICTS.items():
            # Regional year weather variation
            dist_rain_factor = 1.0 + yearly_monsoon_shock[year] + float(rng.normal(0.0, 0.06))
            dist_temp_anom = (-yearly_monsoon_shock[year] * 1.4) + float(rng.normal(0.0, 0.45))

            for crop, c_cfg in CROPS.items():
                season = c_cfg["season"]

                if season == "Kharif":
                    lpa_rain = 920.0 * d_cfg["rain_mult"]
                    rainfall = max(240.0, lpa_rain * dist_rain_factor + float(rng.normal(0, 45)))
                    avg_temp = 28.4 + d_cfg["temp_offset"] + dist_temp_anom + float(rng.normal(0, 0.4))
                    max_temp = avg_temp + 7.2 + float(rng.normal(0.5, 0.7))
                    min_temp = avg_temp - 5.1 + float(rng.normal(0, 0.5))
                    report_date = f"{year}-11-{int(rng.integers(10, 29)):02d}"
                else:
                    lpa_rain = 82.0 * d_cfg["rain_mult"]
                    rainfall = max(12.0, lpa_rain * (1.0 + float(rng.normal(0, 0.25))))
                    avg_temp = 22.8 + d_cfg["temp_offset"] * 0.8 + dist_temp_anom * 0.7 + float(rng.normal(0, 0.4))
                    max_temp = avg_temp + 8.8 + float(rng.normal(0.4, 0.8))
                    min_temp = avg_temp - 7.6 + float(rng.normal(0, 0.6))
                    report_date = f"{year + 1}-04-{int(rng.integers(5, 25)):02d}"

                rain_dev_pct = ((rainfall - lpa_rain) / lpa_rain) * 100.0

                # Soil & management indicators
                soil_ph = float(np.clip(d_cfg["soil_ph"] + rng.normal(0, 0.18), 5.6, 8.6))
                soil_oc = float(np.clip(d_cfg["soil_oc"] + rng.normal(0, 0.05), 0.30, 0.95))
                soil_n = float(np.clip(185.0 + soil_oc * 140.0 + rng.normal(0, 18.0), 110.0, 420.0))
                soil_p = float(np.clip(16.0 + soil_oc * 14.0 + rng.normal(0, 2.8), 7.0, 38.0))
                soil_k = float(np.clip(265.0 + (soil_ph - 6.5) * 45.0 + rng.normal(0, 24.0), 140.0, 460.0))

                irrig_boost = 18.0 if crop in ("Wheat", "Rice") else (5.0 if crop == "Gram" else 0.0)
                irrigation_pct = float(
                    np.clip(
                        d_cfg["irrig_base"] + irrig_boost + (year - 2012) * 0.65 + rng.normal(0, 3.5),
                        5.0,
                        95.0,
                    )
                )
                fertilizer = float(
                    np.clip(
                        c_cfg["base_fert"] * (0.9 + 0.002 * irrigation_pct) + (year - 2012) * 1.1 + rng.normal(0, 8.0),
                        35.0,
                        240.0,
                    )
                )

                # Area dynamics
                area_scale = 1.15 if district in ("Yavatmal", "Nagpur", "Amravati") and crop in ("Cotton", "Soybean") else 0.85
                if crop == "Rice" and district in ("Bhandara", "Chandrapur"):
                    area_scale = 1.65
                elif crop == "Rice" and district in ("Akola", "Yavatmal"):
                    area_scale = 0.25
                area_sown = float(max(3500.0, c_cfg["base_area_ha"] * area_scale * (1.0 + rng.normal(0, 0.07))))

                # Agronomic yield response (synthetic functional relationship)
                # Moisture curve: Gaussian around optimal rain, buffered by irrigation
                rain_gap = (rainfall - c_cfg["opt_rain"]) / c_cfg["rain_sigma"]
                moisture_factor = np.exp(-0.42 * (rain_gap ** 2))
                irrigation_buffer = 1.0 + (1.0 - moisture_factor) * (irrigation_pct / 100.0) * 0.58
                effective_moisture = np.clip(moisture_factor * irrigation_buffer, 0.42, 1.08)

                # Heat stress penalty above threshold
                heat_excess = max(0.0, max_temp - c_cfg["heat_thr"])
                heat_factor = float(np.clip(1.0 - 0.045 * heat_excess, 0.65, 1.0))

                # Nutrient & soil factor
                soil_fert_factor = (
                    0.82
                    + 0.16 * (soil_oc / 0.60)
                    + 0.08 * np.log1p(fertilizer / c_cfg["base_fert"])
                    - 0.03 * abs(soil_ph - 7.1)
                )

                raw_yield = (
                    c_cfg["base_yield"]
                    * d_cfg["yield_mult"]
                    * (1.0 + tech_trend)
                    * effective_moisture
                    * heat_factor
                    * soil_fert_factor
                )
                yield_t_ha = float(np.clip(raw_yield + rng.normal(0, c_cfg["base_yield"] * 0.055), 0.28, 4.6))

                # Harvest loss increases under severe moisture/heat stress
                harvest_ratio = float(np.clip(0.975 - 0.06 * max(0.0, 0.8 - effective_moisture) + rng.normal(0, 0.008), 0.82, 0.995))
                area_harvested = round(area_sown * harvest_ratio, 2)
                production_tonnes = round(area_harvested * yield_t_ha, 2)
                yield_t_ha = round(production_tonnes / area_harvested, 4)

                # Market arrivals & modal price (inverse supply-price elasticity + inflation)
                arrivals_tonnes = round(production_tonnes * float(np.clip(0.58 + rng.normal(0, 0.05), 0.35, 0.82)), 2)
                supply_ratio = yield_t_ha / (c_cfg["base_yield"] * d_cfg["yield_mult"])
                modal_price = round(
                    c_cfg["base_price"] * price_inflation * (supply_ratio ** -0.28) * (1.0 + rng.normal(0, 0.04)),
                    2,
                )

                rows.append(
                    {
                        "record_id": f"SYN-{record_idx:04d}",
                        "state": "Maharashtra",
                        "district": district,
                        "crop": crop,
                        "season": season,
                        "year": year,
                        "report_date": report_date,
                        "area_sown_ha": round(area_sown, 2),
                        "area_harvested_ha": area_harvested,
                        "production_tonnes": production_tonnes,
                        "yield_t_ha": yield_t_ha,
                        "seasonal_rainfall_mm": round(rainfall, 2),
                        "rainfall_deviation_pct": round(rain_dev_pct, 2),
                        "avg_temp_c": round(avg_temp, 2),
                        "max_temp_c": round(max_temp, 2),
                        "min_temp_c": round(min_temp, 2),
                        "soil_ph": round(soil_ph, 2),
                        "soil_oc_pct": round(soil_oc, 3),
                        "soil_n_kg_ha": round(soil_n, 2),
                        "soil_p_kg_ha": round(soil_p, 2),
                        "soil_k_kg_ha": round(soil_k, 2),
                        "irrigation_coverage_pct": round(irrigation_pct, 2),
                        "fertilizer_kg_ha": round(fertilizer, 2),
                        "modal_price_inr_qtl": modal_price,
                        "market_arrivals_tonnes": arrivals_tonnes,
                        "data_source_tag": "SYNTHETIC_DEMO_DES_IMD_AGMARKNET",
                    }
                )
                record_idx += 1

    return pd.DataFrame(rows)


def _inject_realistic_quality_issues(df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Inject controlled, reproducible data quality defects into a copy of the
    synthetic panel so Week 2 cleaning procedures can be demonstrated and tested.
    """
    rng = np.random.default_rng(seed + 101)
    dirty = df.copy()
    dirty["year"] = dirty["year"].astype(object)

    # 1. State / District / Crop / Season formatting & alias anomalies
    state_indices = rng.choice(dirty.index, size=24, replace=False)
    for i, idx in enumerate(state_indices):
        dirty.loc[idx, "state"] = ["maharashtra", "MH", "Maharashtra ", "MAHARASHTRA"][i % 4]

    dist_variants = {"Nagpur": "nagpur ", "Yavatmal": "Yavatmaal", "Amravati": "Amraoti", "Bhandara": "Bhandara "}
    for orig, typo in dist_variants.items():
        candidates = dirty[dirty["district"] == orig].index[:4]
        dirty.loc[candidates, "district"] = typo

    crop_aliases = {"Rice": "Paddy", "Soybean": "Soyabean", "Gram": "Bengal Gram", "Tur": "Arhar", "Cotton": "cotton "}
    for orig, alias in crop_aliases.items():
        candidates = dirty[dirty["crop"] == orig].index[:4]
        dirty.loc[candidates, "crop"] = alias

    season_variants = rng.choice(dirty.index, size=16, replace=False)
    for i, idx in enumerate(season_variants):
        cur = str(dirty.loc[idx, "season"])
        dirty.loc[idx, "season"] = cur.lower() if i % 2 == 0 else f" {cur.upper()} "

    # 2. Incorrect crop-season pairing (categorical error: Wheat tagged Kharif)
    wheat_rows = dirty[dirty["crop"] == "Wheat"].index[:2]
    dirty.loc[wheat_rows, "season"] = "Kharif"

    # 3. Mixed date & year formats
    date_indices = rng.choice(dirty.index, size=20, replace=False)
    for i, idx in enumerate(date_indices):
        y, m, d = str(dirty.loc[idx, "report_date"]).split("-")
        dirty.loc[idx, "report_date"] = f"{d}/{m}/{y}" if i % 2 == 0 else f"{m}-{d}-{y}"

    year_indices = rng.choice(dirty.index, size=10, replace=False)
    for idx in year_indices:
        yr = int(dirty.loc[idx, "year"])
        dirty.loc[idx, "year"] = f"{yr}-{str(yr + 1)[-2:]}"

    # 4. Missing values (MCAR/MAR simulation)
    for col, n_miss in [
        ("seasonal_rainfall_mm", 18),
        ("soil_ph", 18),
        ("soil_n_kg_ha", 16),
        ("fertilizer_kg_ha", 16),
        ("modal_price_inr_qtl", 14),
    ]:
        miss_idx = rng.choice(dirty.index, size=n_miss, replace=False)
        dirty.loc[miss_idx, col] = np.nan

    # Recoverable missing yield (production & area_harvested present) + unrecoverable missing yield
    rec_yield_idx = dirty.index[[15, 78, 165, 290, 412]]
    dirty.loc[rec_yield_idx, "yield_t_ha"] = np.nan

    unrec_yield_idx = dirty.index[[45, 210, 520]]
    dirty.loc[unrec_yield_idx, ["yield_t_ha", "production_tonnes"]] = np.nan

    # 5. Mixed measurement units (10x quintal-per-hectare spikes in tonnes/ha columns)
    unit_idx = dirty.index[[25, 190, 440]]
    dirty.loc[unit_idx, "yield_t_ha"] = dirty.loc[unit_idx, "yield_t_ha"] * 10.0
    dirty.loc[unit_idx, "production_tonnes"] = dirty.loc[unit_idx, "production_tonnes"] * 10.0

    # 6. Invalid numerical / domain-violating sensor or entry errors
    dirty.loc[dirty.index[55], "area_sown_ha"] = -140.0
    dirty.loc[dirty.index[95], "area_harvested_ha"] = dirty.loc[dirty.index[95], "area_sown_ha"] * 1.18
    dirty.loc[dirty.index[135], "soil_ph"] = 18.4
    dirty.loc[dirty.index[245], "soil_ph"] = -1.5
    dirty.loc[dirty.index[315], "irrigation_coverage_pct"] = 114.5
    dirty.loc[dirty.index[375], "max_temp_c"] = 79.0
    dirty.loc[dirty.index[485], "seasonal_rainfall_mm"] = -25.0

    # 7. Genuine extreme agricultural shock observations (to be PRESERVED, not deleted!)
    # Record SYN-0110 (2014 severe drought in Yavatmal Cotton) & SYN-0416 (2020 heavy monsoon Bhandara Rice)
    # Already generated via yearly_monsoon_shock, let's sharpen two specific extreme-weather records realistically:
    drought_mask = (dirty["district"] == "Yavatmal") & (dirty["crop"] == "Cotton") & (dirty["year"] == 2014)
    dirty.loc[drought_mask, "seasonal_rainfall_mm"] = 365.0
    dirty.loc[drought_mask, "rainfall_deviation_pct"] = -56.4
    dirty.loc[drought_mask, "yield_t_ha"] = 0.44
    dirty.loc[drought_mask, "production_tonnes"] = round(dirty.loc[drought_mask, "area_harvested_ha"] * 0.44, 2)

    flood_mask = (dirty["district"] == "Bhandara") & (dirty["crop"] == "Rice") & (dirty["year"] == 2020)
    dirty.loc[flood_mask, "seasonal_rainfall_mm"] = 1785.0
    dirty.loc[flood_mask, "rainfall_deviation_pct"] = 56.2
    dirty.loc[flood_mask, "yield_t_ha"] = 1.48
    dirty.loc[flood_mask, "production_tonnes"] = round(dirty.loc[flood_mask, "area_harvested_ha"] * 1.48, 2)

    # 8. Exact duplicates (6 rows) and conflicting source duplicates (2 rows)
    exact_dups = dirty.iloc[[10, 60, 140, 220, 350, 500]].copy()
    conflict_dups = dirty.iloc[[80, 300]].copy()
    conflict_dups["record_id"] = ["SYN-DUP1", "SYN-DUP2"]
    conflict_dups["soil_ph"] = np.nan
    conflict_dups["fertilizer_kg_ha"] = np.nan

    dirty = pd.concat([dirty, exact_dups, conflict_dups], ignore_index=True)
    return dirty


def generate_synthetic_dataset(output_path: Path = DEFAULT_OUTPUT_PATH, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate and persist the raw synthetic agribusiness dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_panel = _generate_clean_panel(seed=seed)
    dirty_panel = _inject_realistic_quality_issues(clean_panel, seed=seed)
    dirty_panel.to_csv(output_path, index=False)
    return dirty_panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Indian agribusiness dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output CSV path.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    args = parser.parse_args()

    df = generate_synthetic_dataset(output_path=args.output, seed=args.seed)
    print(f"[SYNTHETIC DATA] Generated {len(df)} rows -> {args.output}")


if __name__ == "__main__":
    main()
