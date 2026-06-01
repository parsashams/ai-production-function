"""Shared utilities for the AI production function analysis."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"


def ensure_dirs():
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)


def load_analysis_dataset() -> pd.DataFrame:
    """Load the cleaned analysis dataset. Run 01_download_data.py first."""
    path = DATA_DIR / "analysis_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python src/01_download_data.py"
        )
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def add_regression_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Add all constructed variables needed for the regressions."""
    df = df.copy()

    # Core log transforms
    df["log_compute"] = np.log10(df["training_compute_flop"])
    df["log_params"] = np.log10(df["parameters"] * 1e9)
    df["algo_vintage"] = df["date"].dt.year + df["date"].dt.month / 12 - 2012
    df["log_algo"] = np.log(df["algo_vintage"])

    # Regime indicators
    df["post_transformer"] = (df["date"] >= "2017-06-01").astype(int)
    df["post_chinchilla"] = (df["date"] >= "2022-03-01").astype(int)

    # Mean-center for interaction term (reduces multicollinearity)
    df["log_compute_c"] = df["log_compute"] - df["log_compute"].mean()
    df["log_algo_c"] = df["log_algo"] - df["log_algo"].mean()
    df["compute_x_algo_c"] = df["log_compute_c"] * df["log_algo_c"]

    # Also keep uncentered interaction for comparison
    df["compute_x_algo"] = df["log_compute"] * df["log_algo"]

    return df


def fit_model(df, y_col, x_cols, add_const=True):
    """Fit an OLS model and return the results."""
    y = df[y_col].values
    X = df[x_cols].copy()
    if add_const:
        X = sm.add_constant(X)
    return sm.OLS(y, X).fit()


def loo_cv_rmse(df, y_col, x_cols, add_const=True):
    """Leave-one-out cross-validation RMSE."""
    n = len(df)
    y = df[y_col].values
    preds = np.full(n, np.nan)

    for i in range(n):
        train_mask = np.ones(n, dtype=bool)
        train_mask[i] = False
        train_df = df.iloc[train_mask]
        test_df = df.iloc[~train_mask]

        X_train = train_df[x_cols].copy()
        X_test = test_df[x_cols].copy()
        if add_const:
            X_train = sm.add_constant(X_train, has_constant="add")
            X_test = sm.add_constant(X_test, has_constant="add")

        y_train = train_df[y_col].values
        try:
            fit = sm.OLS(y_train, X_train).fit()
            preds[i] = fit.predict(X_test).values[0]
        except Exception:
            pass

    valid = ~np.isnan(preds)
    if valid.sum() == 0:
        return np.nan, 0
    rmse = np.sqrt(np.mean((y[valid] - preds[valid]) ** 2))
    return rmse, int(valid.sum())


def format_coef(coef, se, pval):
    """Format coefficient with significance stars."""
    stars = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
    return f"{coef:>8.2f}{stars}", f"({se:>7.2f})"
