# Crude Oil WTI Forecasting with HDFS & PySpark

**Repository:** [https://github.com/nzrfrz/pyspark-wti-crude-oil-price-forecasting](https://github.com/nzrfrz/pyspark-wti-crude-oil-price-forecasting)

## Project Overview
This pipeline predicts WTI crude oil prices using time-series analysis, wavelet denoising, and machine learning models deployed on Hadoop/Spark.

---

## Pipeline Execution Report

### 1. Data Ingestion (01-data-ingestion.py)
**Purpose:** Download and prepare WTI + Macro economic data from Yahoo Finance

- **Data Source:** Yahoo Finance
- **Date Range:** 2001-01-01 to 2026-05-02
- **Tickers:** WTI (CL=F), USD Index, S&P 500, 10Y Treasury Yield, VIX
- **WTI Data:** 6,361 rows → Cleaned to 5,092 rows (removed weekends)
- **Macro Data:** 6,397 rows
- **Output Location:** `hdfs://localhost:9000/user/wti_project/cleaned_merged_data.parquet`
- **Execution Time:** < 1 second

**Key Statistics:**
- WTI Price mean: $65.26, Std Dev: $24.48, Range: [-$37.63, $145.29]

---

### 2. Rolling LOWESS + Wavelet Denoising (02-rolling-lowess-wavelet.py)
**Purpose:** Extract trend and denoise time-series residuals

- **Algorithm:** Rolling LOWESS trend (window: 252) + Wavelet decomposition (db4, level 1)
- **Configuration:**
  - LOWESS span fraction: 0.2
  - Wavelet threshold multiplier: 0.5
- **Stationarity Test:** ADF test passed (p-value: 1.76e-27) → Residuals are stationary
- **Output Rows:** 5,085
- **Output Location:** `hdfs://localhost:9000/user/wti_project/lowess_wavelet_output.parquet`
- **Execution Time:** 1m 23.38s

---

### 3. Feature Engineering & Train/Test Split (03-fe-and-split-pyspark.py)
**Purpose:** Create lag features and split data chronologically

- **Lag Features:** 7 features (lag-1)
  - Price, Lowess_Trend, Reconstructed_Signal, USD_Index, SP500, US10Y, VIX
- **Data Split:** (Chronological)
  - Training: 4,066 rows (80%)
  - Testing: 508 rows (10%)
  - Unseen: 509 rows (10%)
- **Preprocessing:** Winsorization (1st/99th percentiles) + Min-Max scaling
- **Scaler Metadata:** `hdfs://localhost:9000/user/wti_project/scalers/scaler_meta.json`
- **Output Location:** `hdfs://localhost:9000/user/wti_project/splits/`
- **Execution Time:** 36.99s

---

### 4. MLlib Model Training & Inference (04-mllib-training-inference.py)
**Purpose:** Train & evaluate 3 machine learning models

**Models Trained:**

| Model | RMSE | MAE | MAPE (%) |
|-------|------|-----|----------|
| **LinearRegression** | **0.552** | **0.403** | **0.47%** |
| RandomForest | 2.288 | 1.407 | 1.59% |
| GBT | 2.989 | 1.544 | 1.66% |

**Best Performer:** LinearRegression (RMSE: 0.55 $/barrel, MAPE: 0.47%)

- **Model Storage:** `hdfs://localhost:9000/user/wti_project/mllib_models/`
- **Predictions:** Saved for all 3 models on unseen data
- **Metrics Output:** `hdfs://localhost:9000/user/wti_project/evaluations/mllib_metrics.csv`
- **Execution Time:** 38.74s

---

### 5. Unseen Dataset Evaluation (05-inspecting-unseen-forecast.py)
**Purpose:** Evaluate model performance on completely held-out unseen data (2023-2026)

- **Unseen Set:** 509 rows representing the most recent 10% of data (never used in training/validation)
- **Evaluation:** Combined actual vs predicted prices + error metrics for all 3 models
- **Output Location:** `hdfs://localhost:9000/user/wti_project/unseen_evaluation/`

**Unseen Set Performance Metrics:**

| Model | RMSE | MAE | MAPE (%) |
|-------|------|-----|----------|
| **LinearRegression** | **0.485** | **0.310** | **0.42%** |
| RandomForest | 1.409 | 0.957 | 1.27% |
| GBT | 1.099 | 0.842 | 1.13% |

**Key Findings:**
- **LinearRegression maintains superior performance:** RMSE improved to 0.49 (vs 0.55 on test set), indicating excellent generalization
- **MAPE of 0.42%** on unseen data demonstrates robust price forecasting capability
- All models show **minimal degradation** from test to unseen set, confirming no overfitting
- Sample predictions on unseen dates:
  - 2026-04-30: Actual $105.07 → LR: $105.29 (±$0.22)
  - 2026-04-23: Actual $95.85 → LR: $95.23 (±$0.62)

---

## Total Pipeline Runtime
Approximately **2.5 minutes** end-to-end
