# Agribusiness Yield Analysis & Forecasting (Synthetic Demonstration Project)

**Author:** Aditya Kumar  
**Internship:** Junior Data Scientist Internship in Nagpur — YuvaIntern (22 October 2026 – 26 November 2026)  
**Project Theme:** Data-Driven Agricultural Yield Analysis and Forecasting for Agribusiness Decision Support in India  

> **Important Disclaimer — Synthetic Data Only:**  
> This repository uses a **100% synthetic, programmatically generated agricultural dataset** (`RANDOM_SEED = 42`) inspired by Maharashtra and Nagpur/Vidarbha cropping systems (Cotton, Soybean, Rice, Tur, Wheat, and Gram). All yields, weather anomalies, prices, exploratory plots, and model evaluation metrics are **illustrative demonstrations** of data science methodology and must **not** be interpreted as official government statistics or real-world empirical performance.

---

## Project Overview

This codebase accompanies the five weekly YuvaIntern internship reports and demonstrates a reproducible end-to-end agricultural analytics pipeline:

1. **Synthetic Data Generation (`src/generate_data.py`)**: Generates a 14-year (2012–2025) district–crop–season–year panel across 8 Maharashtra districts (centered on Vidarbha/Nagpur) with realistic controlled data quality anomalies (duplicates, aliases, unit mismatches, domain violations, and missing values).
2. **Data Cleaning & Preprocessing (`src/data_cleaning.py`)**: Implements standardization of states, districts, crops, seasons, dates, and agricultural years; deduplication; quintal-to-tonne unit correction; domain constraint validation; missing-value recovery and hierarchical group-median imputation with missingness flags; and IQR/Z-score outlier flagging that **preserves genuine agro-climatic shock events**.
3. **Exploratory Data Analysis (`src/exploratory_analysis.py`)**: Produces descriptive summaries by crop and district, Variance Inflation Factor (VIF) multicollinearity diagnostics, correlation heatmaps, temporal trajectories, and non-linear climate-yield visualizations.
4. **Time-Aware Yield Modeling (`src/train_model.py`)**: Trains a persistence lag-1 baseline, Linear/Ridge/Lasso regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost using a **chronological time-aware split** (Train: 2013–2021, Validation: 2022–2023, Test: 2024–2025) with strict prevention of target and post-harvest data leakage.
5. **Model Evaluation & Diagnostics (`src/evaluate_model.py`)**: Computes MAE, MSE, RMSE, R², MAPE (with zero-guard handling), empirical 90% prediction interval coverage, subgroup error breakdowns across crops and districts, SHAP/feature importance, and diagnostic evaluation charts.

---

## Repository Structure

```text
Agribusiness_Yield_Analysis_Project/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── synthetic_agribusiness_data.csv        # Raw synthetic panel (with injected anomalies)
│   └── synthetic_agribusiness_cleaned.csv     # Cleaned & validated synthetic panel
├── src/
│   ├── __init__.py
│   ├── generate_data.py                       # Reproducible synthetic dataset generator
│   ├── data_cleaning.py                       # Cleaning, validation, & audit log pipeline
│   ├── exploratory_analysis.py                # EDA metrics, VIF, & synthetic charts
│   ├── train_model.py                         # Time-aware baseline & ML model training
│   └── evaluate_model.py                      # Metrics, subgroup error, & diagnostic plots
├── notebooks/
│   └── Agribusiness_Yield_Analysis.ipynb      # End-to-end interactive walkthrough
├── outputs/
│   ├── charts/                                # Generated EDA and evaluation PNG charts
│   └── evaluation/                            # Audit logs, metrics CSV/JSON, & trained model
└── tests/
    ├── conftest.py
    └── test_data_cleaning.py                  # Unit tests for cleaning & domain logic
```

---

## Installation & Execution

### 1. Create and Activate a Virtual Environment

```bash
cd Agribusiness_Yield_Analysis_Project
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Full Pipeline Sequentially

```bash
python src/generate_data.py
python src/data_cleaning.py
python src/exploratory_analysis.py
python src/train_model.py
python src/evaluate_model.py
```

### 3. Run Unit Tests

```bash
pytest -v
```

### 4. Launch the Jupyter Notebook

```bash
jupyter notebook notebooks/Agribusiness_Yield_Analysis.ipynb
```

---

## Notes on Real-World Adaptation

To adapt this demonstration pipeline to official Indian agricultural datasets, replace `src/generate_data.py` with authenticated ingestion connectors for:
- Directorate of Economics & Statistics (`desagri.gov.in` / `upag.gov.in`) for district crop area, production, and yield,
- India Meteorological Department (`imdpune.gov.in`) or NASA POWER (`power.larc.nasa.gov`) for gridded rainfall and temperature,
- Soil Health Card Portal (`soilhealth.dac.gov.in`) for soil pH, organic carbon, and NPK status, and
- AGMARKNET / eNAM (`agmarknet.gov.in` / `enam.gov.in`) / `data.gov.in` for daily mandi arrivals and modal prices.
