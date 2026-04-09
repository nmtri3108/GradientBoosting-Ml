#!/usr/bin/env python3
"""
Stock sector prediction demo centered on Gradient Boosting.

This script:
1) Downloads latest daily OHLCV data from Yahoo Finance for sector ETFs.
2) Builds engineered tabular features.
3) Trains and compares multiple algorithms.
4) Tunes Gradient Boosting and reports gains.
5) Saves comparison and feature-importance artifacts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


SECTOR_TICKERS: Dict[str, str] = {
    "Technology": "XLK",
    "Financials": "XLF",
    "Energy": "XLE",
    "Consumer Discretionary": "XLY",
    "Healthcare": "XLV",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Communication Services": "XLC",
}

MARKET_CONTEXT_TICKERS: Dict[str, str] = {
    "spy": "SPY",
    "qqq": "QQQ",
    "tlt": "TLT",
    "vix": "^VIX",
    "dxy": "DX-Y.NYB",
    "gold": "GC=F",
    "oil": "CL=F",
}


@dataclass
class DemoArtifacts:
    scores: pd.DataFrame
    best_gb: GradientBoostingClassifier
    feature_names: List[str]
    X_test: pd.DataFrame
    y_test: pd.Series


def _download_ohlcv(
    ticker: str,
    start: str | None,
    end: str | None,
    interval: str,
    period: str | None,
) -> pd.DataFrame:
    kwargs = {"auto_adjust": True, "progress": False, "interval": interval}
    if period:
        kwargs["period"] = period
    else:
        kwargs["start"] = start
        kwargs["end"] = end
    df = yf.download(ticker, **kwargs)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    return df[cols].copy()


def download_sector_data(
    tickers: Dict[str, str],
    start: str | None,
    end: str | None,
    interval: str,
    period: str | None,
) -> pd.DataFrame:
    frames = []
    for sector, ticker in tickers.items():
        df = _download_ohlcv(ticker=ticker, start=start, end=end, interval=interval, period=period)
        if df.empty:
            continue
        required = {"Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(df.columns):
            continue
        df["Sector"] = sector
        df["Ticker"] = ticker
        df["Date"] = df.index
        frames.append(df.reset_index(drop=True))
    if not frames:
        raise RuntimeError("No data downloaded. Check internet connection or ticker list.")
    data = pd.concat(frames, ignore_index=True)
    data["Date"] = pd.to_datetime(data["Date"])
    return data


def download_market_context(
    tickers: Dict[str, str],
    start: str | None,
    end: str | None,
    interval: str,
    period: str | None,
) -> pd.DataFrame:
    ctx_frames = []
    for name, ticker in tickers.items():
        df = _download_ohlcv(ticker=ticker, start=start, end=end, interval=interval, period=period)
        if df.empty or "Close" not in df.columns:
            continue
        df = df[["Close"]].copy()
        df[f"{name}_ret_1"] = df["Close"].pct_change(1)
        df[f"{name}_ret_5"] = df["Close"].pct_change(5)
        df[f"{name}_vol_20"] = df[f"{name}_ret_1"].rolling(20).std()
        df = df.drop(columns=["Close"])
        df["Date"] = pd.to_datetime(df.index)
        ctx_frames.append(df.reset_index(drop=True))
    if not ctx_frames:
        return pd.DataFrame(columns=["Date"])
    out = ctx_frames[0]
    for i in range(1, len(ctx_frames)):
        out = out.merge(ctx_frames[i], on="Date", how="outer")
    out = out.sort_values("Date").ffill()
    return out


def make_features(
    df: pd.DataFrame, market_context: pd.DataFrame, horizon_days: int = 5
) -> Tuple[pd.DataFrame, List[str]]:
    df = df.sort_values(["Ticker", "Date"]).copy()
    sector_codes = {name: idx for idx, name in enumerate(sorted(df["Sector"].unique()))}
    df["sector_code"] = df["Sector"].map(sector_codes).astype(float)

    grp = df.groupby("Ticker", group_keys=False)
    df["daily_return"] = grp["Close"].pct_change()
    df["ma_5"] = grp["Close"].transform(lambda s: s.rolling(5).mean())
    df["ma_20"] = grp["Close"].transform(lambda s: s.rolling(20).mean())
    df["ma_50"] = grp["Close"].transform(lambda s: s.rolling(50).mean())
    df["momentum_5"] = grp["Close"].pct_change(5)
    df["momentum_20"] = grp["Close"].pct_change(20)
    df["momentum_60"] = grp["Close"].pct_change(60)
    df["volatility_20"] = grp["daily_return"].transform(lambda s: s.rolling(20).std())
    df["price_range"] = (df["High"] - df["Low"]) / df["Close"].replace(0, np.nan)
    df["volume_ma_20"] = grp["Volume"].transform(lambda s: s.rolling(20).mean())
    df["volume_ratio"] = df["Volume"] / df["volume_ma_20"].replace(0, np.nan)
    df["close_vs_ma5"] = df["Close"] / df["ma_5"] - 1
    df["close_vs_ma20"] = df["Close"] / df["ma_20"] - 1
    df["close_vs_ma50"] = df["Close"] / df["ma_50"] - 1

    def rsi_14(series: pd.Series) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    df["rsi_14"] = grp["Close"].transform(rsi_14)
    df["market_vol_regime"] = df.groupby("Date")["volatility_20"].transform("mean")
    df["pct_uptrend"] = df.groupby("Date")["close_vs_ma50"].transform(
        lambda x: (x > 0).where(x.notna()).mean()
    )
    df["return_vs_peers"] = df["daily_return"] - df.groupby("Date")["daily_return"].transform("mean")
    df["momentum_5_vs_peers"] = df["momentum_5"] - df.groupby("Date")["momentum_5"].transform("mean")
    df["rsi_rank"] = df.groupby("Date")["rsi_14"].rank(pct=True)
    df["vol_rank"] = df.groupby("Date")["volatility_20"].rank(pct=True)

    df["future_return"] = grp["Close"].pct_change(horizon_days).shift(-horizon_days)
    df["target"] = (df["future_return"] > 0).astype(int)

    if not market_context.empty:
        df = df.merge(market_context, on="Date", how="left")
        ctx_cols = [c for c in market_context.columns if c != "Date"]
        if ctx_cols:
            df[ctx_cols] = df[ctx_cols].ffill()
    else:
        ctx_cols = []

    feature_cols = [
        "sector_code",
        "daily_return",
        "ma_5",
        "ma_20",
        "ma_50",
        "momentum_5",
        "momentum_20",
        "momentum_60",
        "volatility_20",
        "price_range",
        "volume_ratio",
        "close_vs_ma5",
        "close_vs_ma20",
        "close_vs_ma50",
        "rsi_14",
        "market_vol_regime",
        "pct_uptrend",
        "return_vs_peers",
        "momentum_5_vs_peers",
        "rsi_rank",
        "vol_rank",
    ] + ctx_cols
    model_df = df.dropna(subset=feature_cols + ["target"]).copy()
    return model_df, feature_cols


def time_split(df: pd.DataFrame, test_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    unique_dates = np.sort(df["Date"].unique())
    split_idx = int((1 - test_ratio) * len(unique_dates))
    split_date = unique_dates[split_idx]
    train_df = df[df["Date"] < split_date].copy()
    test_df = df[df["Date"] >= split_date].copy()
    return train_df, test_df


def fit_and_score_model(model, X_train, y_train, X_test, y_test) -> Dict[str, float]:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    out = {
        "accuracy": accuracy_score(y_test, pred),
        "f1": f1_score(y_test, pred, zero_division=0),
    }
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]
        out["roc_auc"] = roc_auc_score(y_test, proba)
    else:
        out["roc_auc"] = np.nan
    return out


def run_demo(
    start: str | None,
    end: str | None,
    output_dir: Path,
    horizon_days: int,
    interval: str,
    period: str | None,
    do_tuning: bool = True,
    tuning_iter: int = 20,
) -> DemoArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading sector and market context data from Yahoo Finance...")
    raw = download_sector_data(
        SECTOR_TICKERS, start=start, end=end, interval=interval, period=period
    )
    market_ctx = download_market_context(
        MARKET_CONTEXT_TICKERS, start=start, end=end, interval=interval, period=period
    )
    print(
        f"Downloaded rows: {len(raw):,} | sectors: {raw['Sector'].nunique()} | "
        f"date range: {raw['Date'].min().date()} -> {raw['Date'].max().date()}"
    )
    print(
        f"Market context columns: {len([c for c in market_ctx.columns if c != 'Date'])}"
    )

    model_df, feature_cols = make_features(raw, market_ctx, horizon_days=horizon_days)
    train_df, test_df = time_split(model_df, test_ratio=0.2)
    X_train, y_train = train_df[feature_cols], train_df["target"]
    X_test, y_test = test_df[feature_cols], test_df["target"]
    print(f"Train rows: {len(train_df):,} | Test rows: {len(test_df):,}")
    print(f"Positive class ratio: train={y_train.mean():.3f}, test={y_test.mean():.3f}")

    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=42)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, random_state=42
        ),
        "Gradient Boosting (default)": GradientBoostingClassifier(random_state=42),
    }

    # Optional advanced external models if installed.
    try:
        from xgboost import XGBClassifier  # type: ignore

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="logloss",
        )
    except Exception:
        pass
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        models["LightGBM"] = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42
        )
    except Exception:
        pass

    rows = []
    for name, model in models.items():
        scores = fit_and_score_model(model, X_train, y_train, X_test, y_test)
        rows.append({"model": name, **scores})
        print(
            f"{name:27s} | accuracy={scores['accuracy']:.4f} "
            f"| f1={scores['f1']:.4f} | roc_auc={scores['roc_auc']:.4f}"
        )
    score_df = pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)

    best_gb = GradientBoostingClassifier(random_state=42).fit(X_train, y_train)
    if do_tuning:
        # Tune GB (core demo requirement from slides).
        print("\nTuning Gradient Boosting with TimeSeriesSplit...")
        base_gb = GradientBoostingClassifier(random_state=42)
        param_dist = {
            "n_estimators": [80, 120, 160, 220, 300],
            "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "max_depth": [2, 3, 4],
            "min_samples_leaf": [5, 10, 20],
            "subsample": [0.7, 0.85, 1.0],
        }
        tscv = TimeSeriesSplit(n_splits=4)
        gb_search = RandomizedSearchCV(
            estimator=base_gb,
            param_distributions=param_dist,
            n_iter=tuning_iter,
            cv=tscv,
            scoring="accuracy",
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )
        gb_search.fit(X_train, y_train)
        best_gb = gb_search.best_estimator_
        tuned_scores = fit_and_score_model(best_gb, X_train, y_train, X_test, y_test)
        print("Best tuned GB params:", gb_search.best_params_)
        print(
            f"Tuned GB test: accuracy={tuned_scores['accuracy']:.4f}, "
            f"f1={tuned_scores['f1']:.4f}, roc_auc={tuned_scores['roc_auc']:.4f}"
        )

        score_df = pd.concat(
            [
                score_df,
                pd.DataFrame([{"model": "Gradient Boosting (tuned)", **tuned_scores}]),
            ],
            ignore_index=True,
        ).sort_values("accuracy", ascending=False)

    score_path = output_dir / "model_comparison.csv"
    score_df.to_csv(score_path, index=False)
    print(f"\nSaved model comparison to {score_path}")

    # Save feature importance for GB only (interpretable section in slides).
    fi = pd.DataFrame(
        {"feature": feature_cols, "importance": best_gb.feature_importances_}
    ).sort_values("importance", ascending=False)
    fi_path = output_dir / "gb_feature_importance.csv"
    fi.to_csv(fi_path, index=False)
    print(f"Saved GB feature importance to {fi_path}")

    latest_date = model_df["Date"].max()
    latest_rows = (
        model_df.loc[model_df["Date"] == latest_date, ["Date", "Sector", "Ticker"] + feature_cols]
        .copy()
        .drop_duplicates(subset=["Sector", "Ticker"])
    )
    if not latest_rows.empty and hasattr(best_gb, "predict_proba"):
        latest_rows["prob_up"] = best_gb.predict_proba(latest_rows[feature_cols])[:, 1]
        latest_rows["signal"] = np.where(latest_rows["prob_up"] >= 0.5, "LONG", "FLAT/SHORT")
        latest_rows = latest_rows.sort_values("prob_up", ascending=False)
        signal_path = output_dir / "latest_signals.csv"
        latest_rows[["Date", "Sector", "Ticker", "prob_up", "signal"]].to_csv(
            signal_path, index=False
        )
        print(f"Saved latest tradable signals to {signal_path}")

    return DemoArtifacts(
        scores=score_df,
        best_gb=best_gb,
        feature_names=feature_cols,
        X_test=X_test,
        y_test=y_test,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gradient boosting stock-sector demo with algorithm comparison."
    )
    parser.add_argument("--start", type=str, default="2015-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="End date YYYY-MM-DD (default: today/latest available)",
    )
    parser.add_argument(
        "--horizon-days",
        type=int,
        default=5,
        help="Prediction horizon in bars (days for 1d, bars for intraday)",
    )
    parser.add_argument(
        "--dataset-mode",
        type=str,
        default="daily",
        choices=["daily", "intraday"],
        help="daily: long history EOD; intraday: latest bars for near-real-time use",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default=None,
        help="Yahoo interval, auto-set if omitted (daily->1d, intraday->1h)",
    )
    parser.add_argument(
        "--period",
        type=str,
        default=None,
        help="Yahoo period for intraday mode (e.g. 30d, 60d, 730d)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for CSV result artifacts",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip GB hyperparameter search to run faster",
    )
    parser.add_argument(
        "--tuning-iter",
        type=int,
        default=20,
        help="Number of randomized hyperparameter search iterations",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset_mode == "intraday":
        if args.interval is None:
            args.interval = "1h"
        if args.period is None:
            args.period = "60d"
        args.start = None
        args.end = None
    else:
        if args.interval is None:
            args.interval = "1d"
        if args.end is None:
            args.end = str(date.today())
    run_demo(
        start=args.start,
        end=args.end,
        output_dir=Path(args.output_dir),
        horizon_days=args.horizon_days,
        interval=args.interval,
        period=args.period,
        do_tuning=not args.skip_tuning,
        tuning_iter=args.tuning_iter,
    )


if __name__ == "__main__":
    main()
