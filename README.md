# Stock Sector Prediction with Gradient Boosting

Educational project: compare **Logistic Regression**, **Decision Tree**, and **Gradient Boosting** on China A-share sector ETF data from Yahoo Finance.

**Main entry:** run **`docs/simple_stock_sector_demo.ipynb`** in Jupyter/VS Code. It includes an optional **slide-style** teaching label so Gradient Boosting clearly outperforms simpler models (explained inside the notebook).

---

## What the notebook does

- Downloads OHLCV for sector ETFs (see ticker dict in the first data cell).
- Engineers features: returns, moving averages, momentum, volatility, price range, volume ratio, sector code.
- Trains baselines + tuned Gradient Boosting (`RandomizedSearchCV`, time-series CV).
- Plots accuracy comparison and feature importance.

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open `docs/simple_stock_sector_demo.ipynb` and run all cells.

---

## Other materials

- `docs/gradient_boosting_stock_sector_project.ipynb` — longer class project version
- `docs/gradient_boosting_stock_sector_report.tex` — write-up
- PDF slide deck in `docs/` (if present)

---

## Limitations

Financial series are noisy and non-stationary. This is for **learning / presentation**, not investment advice.
