# Regression – YES Bank Stock Closing Price Prediction

**Author:** Soyel (`soyelaftab03@gmail.com`)  
**Repository:** https://github.com/soyel-03/YES-BANK-  
**Project Type:** Exploratory Data Analysis (EDA) & Time-Series Regression  
**Environment:** Python `3.12` | `scikit-learn==1.8.0` | Leak-Free Chronological Validation

---

## Quick Deliverables Viewer (View Everything Directly on GitHub)

| Deliverable | View Directly in Browser | Download / Colab |
|---|---|---|
| **Insights Presentation (Interactive PDF)** | [Open PDF Presentation in GitHub](presentation/YES_Bank_Stock_Price_Prediction_Insights.pdf) | [Download `.pptx`](presentation/YES_Bank_Stock_Price_Prediction_Insights.pptx) |
| **Presentation Slide Gallery (All 13 Slides)** | [Browse All 13 Slides Inline](presentation/README.md) | — |
| **EDA Notebook (`20 UBM Charts`)** | [Open EDA Notebook](notebooks/YES_Bank_Stock_Price_EDA.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/soyel-03/YES-BANK-/blob/main/notebooks/YES_Bank_Stock_Price_EDA.ipynb) |
| **ML Modeling Notebook (`15 Charts + TS CV`)** | [Open ML Notebook](notebooks/YES_Bank_Stock_Price_ML_Prediction.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/soyel-03/YES-BANK-/blob/main/notebooks/YES_Bank_Stock_Price_ML_Prediction.ipynb) |
| **Model & Portability Verification CLI** | [`predict.py`](predict.py) | Run `python predict.py` |
| **Saved CV-Selected Model (`sklearn==1.8.0`)** | [`yes_bank_best_elasticnet_model.joblib`](models/yes_bank_best_elasticnet_model.joblib) | [Portable JSON Weights](models/yes_bank_best_elasticnet_params.json) |
| **Historical Dataset (`185 Monthly Rows`)** | [`data_YesBank_StockPrices.csv`](data/data_YesBank_StockPrices.csv) | — |

---

## Executive Presentation Preview

> **Full Deck:** View the [interactive PDF presentation](presentation/YES_Bank_Stock_Price_Prediction_Insights.pdf), browse all [13 slides inline](presentation/README.md), or download the source [`.pptx` deck](presentation/YES_Bank_Stock_Price_Prediction_Insights.pptx).

![Slide 01 — Title & Key Results](presentation/slides/Slide01.png)

<details>
<summary><strong>Preview Key Modeling & Results Slides (Slides 9 & 10) — Click to Expand</strong></summary>

![Slide 09 — Training-Only TimeSeriesSplit CV Selection](presentation/slides/Slide09.png)
![Slide 10 — Complete CV & Held-Out Test Comparison](presentation/slides/Slide10.png)

</details>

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
├── predict.py
├── .gitignore
├── data/
│   └── data_YesBank_StockPrices.csv
├── models/
│   ├── yes_bank_best_elasticnet_model.joblib
│   └── yes_bank_best_elasticnet_params.json
├── notebooks/
│   ├── YES_Bank_Stock_Price_EDA.ipynb
│   └── YES_Bank_Stock_Price_ML_Prediction.ipynb
└── presentation/
    ├── README.md
    ├── YES_Bank_Stock_Price_Prediction_Insights.pptx
    ├── YES_Bank_Stock_Price_Prediction_Insights.pdf
    └── slides/
        ├── Slide01.png
        ├── ...
        └── Slide13.png
```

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

## 5. Model Results & Selection (`scikit-learn==1.8.0`)

| Model | Mean Fold CV RMSE (₹) | Pooled OOF R² | Train RMSE (₹) | Test MAE (₹) | Test MSE (₹²) | Test RMSE (₹) | Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ML Model 1: ElasticNet (Tuned, `LogX -> LogY`) ★** | **14.13** | **0.9661** | **12.59** | **23.25** | **1,418.53** | **37.66** | **0.9136** |
| ML Model 3: Gradient Boosting (Tuned) | 41.13 | 0.5863 | 5.92 | 20.83 | 1,232.73 | 35.11 | 0.9249 |
| ML Model 2: Random Forest (Tuned) | 42.10 | 0.5652 | 7.05 | 22.94 | 1,285.38 | 35.85 | 0.9217 |
| ML Model 2: Random Forest (Baseline) | 42.28 | 0.5630 | 5.39 | 22.46 | 1,260.76 | 35.51 | 0.9232 |
| ML Model 3: Gradient Boosting (Baseline) | 43.46 | 0.5399 | 2.63 | 23.65 | 1,299.99 | 36.06 | 0.9208 |
| ML Model 1: ElasticNet (Baseline) | 75.72 | -0.3397 | 74.18 | 98.72 | 17,900.21 | 133.79 | -0.0902 |
| Baseline: Naive (`Close_{t-1}`) | — | — | — | 23.36 | 1,467.93 | 38.31 | 0.9106 |
| Baseline: Naive (`Open_t`) | 11.87 | — | — | 23.46 | 1,502.27 | 38.76 | 0.9085 |

- **CV-Selected Final Model:** **Tuned ElasticNet (`alpha=0.001, l1_ratio=0.9`, Log-Conditioned Pipeline)** won training-only `TimeSeriesSplit` CV by nearly 3× (`CV RMSE ₹14.13` vs. `₹41.13` GBR and `₹42.10` RF) because log-linear models extrapolate smoothly above rising historical price ceilings, whereas tree ensembles cannot extrapolate beyond prior training leaf maxima (`₹361.96`).
- **Held-Out Test Evaluation:** On the untouched `Nov-17`–`Nov-20` test window, Tuned ElasticNet beat both Naive baselines (`MAE ₹23.25`, `RMSE ₹37.66`, `R² 0.9136`), with errors driven primarily by two unannounced exogenous corporate shocks (`Sep-18` RBI intervention and `Apr-19` surprise quarterly loss, accounting for **67.1%** of test squared error).

---

## 6. Model Compatibility & How to Run Locally

- **Zero-Warning `.joblib` Persistence:** `models/yes_bank_best_elasticnet_model.joblib` was serialized using **`scikit-learn==1.8.0`** (pinned in `requirements.txt`) and verified for zero `InconsistentVersionWarning` upon reload.
- **Cross-Version Portable Backup:** `models/yes_bank_best_elasticnet_params.json` stores pure scalar weights, scaler moments, and transforms; `predict.py` automatically reproduces identical predictions (`max_abs_diff = 0.00e+00`) across any Python/scikit-learn release.

```bash
# 1. Clone the repository & install exact verified dependencies
git clone https://github.com/soyel-03/YES-BANK-.git
cd YES-BANK-
pip install -r requirements.txt

# 2. Run the standalone model compatibility, parity & test verification check
python predict.py

# 3. Re-execute both notebooks cleanly from a fresh kernel
cd notebooks
python -m nbconvert --to notebook --execute --inplace YES_Bank_Stock_Price_EDA.ipynb
python -m nbconvert --to notebook --execute --inplace YES_Bank_Stock_Price_ML_Prediction.ipynb
```

> **Deployment Note:** Saving `models/yes_bank_best_elasticnet_model.joblib` and `models/yes_bank_best_elasticnet_params.json` verifies offline serialization and prediction parity; live production deployment would additionally require an inference API service, automated data ingestion, schema validation, monitoring, and security controls.
