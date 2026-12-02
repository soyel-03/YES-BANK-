# Regression – YES Bank Stock Closing Price Prediction

**Author:** Soyel (`soyelaftab03@gmail.com`)  
**Repository:** https://github.com/soyel-03/YES-BANK-  
**Project Type:** Exploratory Data Analysis (EDA) & Time-Series Regression  

---

## 1. Project Objective & Business Context

YES Bank Limited experienced nearly 13 years of rapid share-price compounding from its 2005 listing through mid-2018 before undergoing a severe multi-year collapse following the September 2018 Reserve Bank of India (RBI) governance intervention involving former MD & CEO Rana Kapoor, asset-quality disclosures, and the March 2020 capital reconstruction.

This project investigates YES Bank's historical monthly equity behavior (`Jul 2005 – Nov 2020`) and builds **leak-free regression models** to predict the month-end **closing price (`Close`)** using only information strictly available at prediction time (month start), supported by time-series-aware statistical testing and strict chronological validation.

---

## 2. Repository Structure

```text
YES-BANK-/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── data_YesBank_StockPrices.csv
├── models/
│   └── yes_bank_best_elasticnet_model.joblib
├── notebooks/
│   ├── YES_Bank_Stock_Price_EDA.ipynb
│   └── YES_Bank_Stock_Price_ML_Prediction.ipynb
└── presentation/
    └── YES_Bank_Stock_Price_Prediction_Insights.pptx
```

### Quick Links
- **EDA Notebook (20 UBM Charts):** [notebooks/YES_Bank_Stock_Price_EDA.ipynb](notebooks/YES_Bank_Stock_Price_EDA.ipynb)
- **ML Modeling Notebook:** [notebooks/YES_Bank_Stock_Price_ML_Prediction.ipynb](notebooks/YES_Bank_Stock_Price_ML_Prediction.ipynb)
- **Insights Presentation:** [presentation/YES_Bank_Stock_Price_Prediction_Insights.pptx](presentation/YES_Bank_Stock_Price_Prediction_Insights.pptx)
- **Saved CV-Selected Model:** [models/yes_bank_best_elasticnet_model.joblib](models/yes_bank_best_elasticnet_model.joblib)
- **Historical Dataset:** [data/data_YesBank_StockPrices.csv](data/data_YesBank_StockPrices.csv)

---

## 3. Dataset Overview

- **Source file:** `data/data_YesBank_StockPrices.csv`
- **Dimensions:** `185` consecutive monthly observations (`Jul-05` to `Nov-20`) × `5` columns (`Date`, `Open`, `High`, `Low`, `Close` in INR ₹).
- **Data Integrity:** `0` missing values, `0` duplicate rows, `0` skipped months, and `0` OHLC consistency violations (`0 < Low <= min(Open, Close)` and `High >= max(Open, Close)`).
- **Target (`Close`):** Ranges from **₹9.98** (`Mar-09`) to **₹367.90** (`Jul-18`; intra-month `High` peaked at **₹404.00** in `Aug-18`), mean **₹105.20**, median **₹62.54**, skewness **+1.2647** (`log(Close)` reduces skewness to **-0.0272**). Post-`Sep-18`, the stock suffered a **-96.75%** peak-to-trough drawdown (`₹11.95` in `Jul-20`, closing `Nov-20` at `₹14.67`).

---

## 4. Methodology

### Exploratory Data Analysis (`notebooks/YES_Bank_Stock_Price_EDA.ipynb`)
- **20 distinct UBM-structured charts** (Univariate, Bivariate, Multivariate), including distribution/log-normality checks, regime volatility boxplots, monthly candlestick & shifted moving averages, ACF/PACF unit-root diagnostics, correlation heatmaps, pair plots, opening-gap distributions, and prior-candle position analysis.

### Time-Series-Aware Hypothesis Testing ($\alpha = 0.05$)
Because `Close` is an I(1) non-stationary series (`ADF p = 0.3291`) and monthly volatility is serially correlated (`ADF p = 0.0231`), all three hypotheses account explicitly for time-series dependence:
1. **H1 — Inter-Month Continuity (`Close_t` -> `Open_{t+1}`):** Newey–West HAC Log-OLS slope **0.99825** ($t_{HAC} = 969.64, p < 10^{-300}$) and stationary first differences ($\Delta \text{Close}_t$ vs. $\Delta \text{Open}_{t+1}$: Pearson **$r = 0.99802, p = 1.97 \times 10^{-219}$**; Ljung–Box gap white-noise $p = 0.47–0.77$) confirm strong continuity without unit-root spuriousness.
2. **H2 — Post-Sep-2018 Crisis Volatility Shift:** Moving-Block Bootstrap ($L=4$ months, $B=5,000$) shows a **+17.61 pp** median volatility jump (`17.54% -> 35.15%`, $p < 0.0002$), and AR(1)-controlled Newey–West HAC regression confirms a **+21.01 pp** crisis shift ($t_{HAC} = 2.36, p = 0.0183$).
3. **H3 — Volatility Clustering (`Range_Pct`):** Ljung–Box portmanteau tests reject white noise across lags 1–6 ($Q(6) = 63.67, p = 8.07 \times 10^{-12}$), backed by HAC AR(1) ($\hat{\phi}_1 = 0.2460, p = 0.0114$) and Spearman $\rho = 0.4189$ ($p = 3.27 \times 10^{-9}$).

### Leak-Free Feature Engineering & Chronological Validation (`notebooks/YES_Bank_Stock_Price_ML_Prediction.ipynb`)
- **Zero Look-Ahead Leakage:** Contemporaneous `High_t` and `Low_t` are strictly excluded; all predictors rely exclusively on `Open_t` and shifted historical windows (`t-1` to `t-3`), verified by an automated invariance assertion test.
- **8 Orthogonal Predictors (`all VIF <= 2.24`):** `Open` / `Log_Open`, `Open_Gap_Pct`, `Prev_Range_Pct`, `Open_vs_MA3`, `Vol_3M_Pct`, `Close_Position_Lag1`, `Month_Sin`, `Month_Cos` (`181` usable rows after dropping the first 4 rows `Jul-05`–`Oct-05` lacking a 3-month return volatility window).
- **Chronological 80/20 Split:** Train = `144` months (`Nov-05` to `Oct-17`); Held-Out Test = `37` months (`Nov-17` to `Nov-20`); **no random shuffling**.
- **Training-Only CV Selection:** Hyperparameter tuning and final model selection used **5-fold expanding-window `TimeSeriesSplit` CV on training data only** (without touching the test set).

---

## 5. Model Results & Selection

| Model | Mean Fold CV RMSE (₹) | Pooled OOF CV RMSE (₹) | Pooled OOF R² | Held-Out Test MAE (₹) | Held-Out Test MSE (₹²) | Held-Out Test RMSE (₹) | Held-Out Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ML Model 1: ElasticNet (Tuned, `LogX -> LogY`) ★** | **14.13** | **15.85** | **0.9661** | **23.25** | **1,418.53** | **37.66** | **0.9136** |
| ML Model 3: Gradient Boosting (Tuned) | 41.14 | 55.36 | 0.5861 | 20.83 | 1,232.73 | 35.11 | 0.9249 |
| ML Model 2: Random Forest (Tuned) | 42.11 | 56.76 | 0.5650 | 22.80 | 1,276.90 | 35.73 | 0.9222 |
| Baseline: Naive (`Close_{t-1}`) | — | — | — | 23.36 | 1,467.93 | 38.31 | 0.9106 |
| Baseline: Naive (`Open_t`) | 11.87 | — | — | 23.46 | 1,502.27 | 38.76 | 0.9085 |

- **CV-Selected Final Model:** **Tuned ElasticNet (`alpha=0.001, l1_ratio=0.9`, Log-Conditioned Pipeline)** won training-only `TimeSeriesSplit` CV by nearly 3× (`CV RMSE ₹14.13` vs. `₹41.14` GBR and `₹42.11` RF) because log-linear models extrapolate smoothly above rising historical price ceilings, whereas tree ensembles cannot extrapolate beyond prior training leaf maxima (`₹361.96`).
- **Held-Out Test Evaluation:** On the untouched `Nov-17`–`Nov-20` test window, Tuned ElasticNet beat both Naive baselines (`MAE ₹23.25`, `RMSE ₹37.66`, `R² 0.9136`), with errors driven primarily by two unannounced exogenous corporate shocks (`Sep-18` RBI intervention and `Apr-19` surprise quarterly loss, accounting for **67.1%** of test squared error).

---

## 6. How to Run Locally

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/soyel-03/YES-BANK-.git
   cd YES-BANK-
   pip install -r requirements.txt
   ```
2. **Execute the notebooks from a fresh kernel:**
   ```bash
   cd notebooks
   python -m nbconvert --to notebook --execute --inplace YES_Bank_Stock_Price_EDA.ipynb
   python -m nbconvert --to notebook --execute --inplace YES_Bank_Stock_Price_ML_Prediction.ipynb
   ```
3. **Verify the saved model artifact:**
   ```python
   import joblib
   artifact = joblib.load("models/yes_bank_best_elasticnet_model.joblib")
   print(artifact["model_name"], artifact["test_metrics"])
   ```

> **Deployment Note:** Saving `models/yes_bank_best_elasticnet_model.joblib` verifies offline serialization and prediction parity; live production deployment would additionally require an inference API service, automated data ingestion, schema validation, monitoring, and security controls.
