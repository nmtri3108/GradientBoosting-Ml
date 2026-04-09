# Stock Sector Prediction with Gradient Boosting

This project predicts whether a stock sector ETF is likely to go up over the next few bars (or days), using machine learning.

It is designed for both:
- **Learning** (understanding Gradient Boosting and model comparison)
- **Practical demo use** (near-real-time signal updates through a UI)

---

## 1) What This Project Does

At a high level, the project:
- downloads market data from Yahoo Finance
- creates technical and market-context features
- trains several ML models
- compares model performance
- generates the latest sector signals (probability of moving up)

Output files:
- `outputs/model_comparison.csv` - performance of all models
- `outputs/gb_feature_importance.csv` - which features matter most for Gradient Boosting
- `outputs/latest_signals.csv` - latest sector-level probabilities and LONG/FLAT signals

---

## 2) Problem Definition (Simple)

For each sector ETF (like `XLK`, `XLF`, `XLE`), the model predicts:
- **Target = 1**: next horizon return is positive
- **Target = 0**: next horizon return is not positive

So this is a **binary classification** problem.

---

## 3) What Is Gradient Boosting? (Beginner Version)

Gradient Boosting is an ensemble method that builds many small decision trees **sequentially**.

Idea:
1. Train one weak tree.
2. Check where it makes mistakes.
3. Train the next tree to reduce those mistakes.
4. Repeat many times.
5. Combine all trees into one stronger model.

Why this is useful:
- a single tree can be unstable
- linear models can miss nonlinear patterns
- boosting can capture nonlinear interactions better

In short: Gradient Boosting learns from errors step by step.

---

## 4) Why This Project Uses Multiple Models

We do not only train Gradient Boosting. We compare against:
- Logistic Regression
- Decision Tree
- Random Forest
- HistGradientBoosting
- Gradient Boosting (default + tuned)
- Optional: XGBoost / LightGBM (if installed)

Why compare?
- to verify if Gradient Boosting truly adds value
- to avoid trusting one model blindly
- to show trade-offs between simplicity, speed, and accuracy

---

## 5) Data Sources and Features

### Sector universe
Main sector ETFs:
- `XLK`, `XLF`, `XLE`, `XLY`, `XLV`, `XLI`, `XLB`, `XLC`

### Market context proxies
Added to improve realism:
- `SPY`, `QQQ`, `TLT`, `^VIX`, `DX-Y.NYB`, `GC=F`, `CL=F`

### Feature examples
- daily return
- moving averages (`ma_5`, `ma_20`, `ma_50`)
- momentum (`momentum_5`, `momentum_20`, `momentum_60`)
- volatility
- RSI
- cross-sectional ranks and peer-relative signals
- market regime features (`pct_uptrend`, market volatility context)

Why this matters:
raw OHLCV data is often not enough; features turn price history into learnable signals.

---

## 6) Two Run Modes

### Normal mode (research/backtest style)
- Uses daily bars (`1d`)
- Long historical range
- Better for explanation, comparison, and reproducible study

### Realtime mode (near-real-time demo)
- Uses intraday bars (for example `1h`)
- Updates latest signals on refresh
- Good for operational demo and monitoring

Important note:
- This is **near-real-time**, not tick-level exchange streaming.
- Yahoo data updates by bar interval and provider latency.

---

## 7) Project Files

- `stock_sector_demo.py` - core pipeline (data, features, training, evaluation, exports)
- `stock_sector_ui.py` - Streamlit UI (Normal + Realtime mode)
- `docs/simple_stock_sector_demo.ipynb` - beginner notebook for quick experimentation
- `requirements.txt` - dependencies

---

## 8) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 9) How to Run (CLI)

### Daily default run
```bash
python stock_sector_demo.py
```

### Intraday near-real-time run
```bash
python stock_sector_demo.py --dataset-mode intraday --interval 1h --period 60d --horizon-days 5
```

### Faster run (skip hyperparameter tuning)
```bash
python stock_sector_demo.py --skip-tuning
```

### Custom daily window
```bash
python stock_sector_demo.py --start 2018-01-01 --end 2026-04-08 --horizon-days 5
```

---

## 10) How to Run (UI)

```bash
streamlit run stock_sector_ui.py
```

In UI:
- choose `Normal` or `Realtime`
- set horizon and tuning options
- click **Run Model** (or enable auto-run in Realtime mode)

Realtime extras in UI:
- auto refresh interval
- optional auto-run on each refresh

---

## 11) How to Read the Outputs

### `model_comparison.csv`
Main columns:
- `accuracy`: percent correct labels
- `f1`: balance between precision and recall
- `roc_auc`: ranking quality of predicted probabilities

### `gb_feature_importance.csv`
Higher importance means the model relied more on that feature.

### `latest_signals.csv`
For each sector:
- `prob_up`: model probability of positive move
- `signal`: simple action label (`LONG` or `FLAT/SHORT`)

---

## 12) Limitations (Important)

- financial data is noisy and non-stationary
- regime changes can break historical patterns
- model performance can degrade in new market conditions
- this is educational/demo code, not investment advice

Use outputs as decision support, not guaranteed prediction.

---

## 13) Why This Is a Good Learning Project

This repo helps you understand:
- how a full ML pipeline is built end-to-end
- why feature engineering is critical in finance
- how boosting differs from linear and single-tree models
- how to move from notebook-style experiment to a usable UI workflow

