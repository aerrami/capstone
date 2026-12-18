"""Ridge baseline model and reporting utilities."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CAT_FEATS, NUMERIC_FEATS, TARGET

RANDOM_STATE: int = 20251215


def make_preprocessor(
    numeric_feats: Iterable[str] = NUMERIC_FEATS,
    cat_feats: Iterable[str] = CAT_FEATS,
) -> ColumnTransformer:
    """Standard-scale numeric columns, one-hot-encode categorical columns."""
    return ColumnTransformer(
        [
            ("num", StandardScaler(), list(numeric_feats)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(cat_feats)),
        ]
    )


def split_xy(
    df: pd.DataFrame,
    numeric_feats: Iterable[str] = NUMERIC_FEATS,
    cat_feats: Iterable[str] = CAT_FEATS,
    target: str = TARGET,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
):
    """Return X_train, X_test, y_train, y_test for the standard 80/20 split."""
    X = df[list(numeric_feats) + list(cat_feats)]
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def ridge_pipeline(alpha: float = 1.0) -> Pipeline:
    """Ridge regressor in a preprocessor pipeline."""
    return Pipeline(
        [
            ("pre", make_preprocessor()),
            ("model", Ridge(alpha=alpha, random_state=RANDOM_STATE)),
        ]
    )


def tune_ridge(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    alpha_grid: Iterable[float] | None = None,
    cv: int = 5,
) -> GridSearchCV:
    """Grid-search Ridge alpha on log-RMSE (lower is better)."""
    if alpha_grid is None:
        alpha_grid = np.logspace(-3, 3, 13)
    search = GridSearchCV(
        ridge_pipeline(),
        param_grid={"model__alpha": list(alpha_grid)},
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search


def report(name: str, y_true_log: pd.Series, y_pred_log: np.ndarray) -> dict:
    """One-row metric dict: RMSE_log, R2_log, MAE_$, MAPE_%."""
    rmse_log = np.sqrt(mean_squared_error(y_true_log, y_pred_log))
    r2 = r2_score(y_true_log, y_pred_log)
    y_true_dollar = np.expm1(np.asarray(y_true_log, dtype=float))
    y_pred_dollar = np.expm1(np.asarray(y_pred_log, dtype=float))
    mae = mean_absolute_error(y_true_dollar, y_pred_dollar)
    mask = y_true_dollar > 0
    mape = (
        np.abs(y_true_dollar[mask] - y_pred_dollar[mask]) / y_true_dollar[mask]
    ).mean()
    return {
        "model": name,
        "RMSE_log": rmse_log,
        "R2_log": r2,
        "MAE_$": mae,
        "MAPE_%": 100 * mape,
    }


def baseline_table(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict]:
    """Train mean, linear regression, Ridge-CV on the split and return (table, fitted)."""
    mean_baseline = Pipeline(
        [("pre", make_preprocessor()), ("model", DummyRegressor(strategy="mean"))]
    ).fit(X_train, y_train)
    linreg = Pipeline(
        [("pre", make_preprocessor()), ("model", LinearRegression())]
    ).fit(X_train, y_train)
    ridge_search = tune_ridge(X_train, y_train)

    table = pd.DataFrame(
        [
            report("Mean baseline", y_test, mean_baseline.predict(X_test)),
            report("Linear regression", y_test, linreg.predict(X_test)),
            report("Ridge (CV-tuned)", y_test, ridge_search.predict(X_test)),
        ]
    )
    fitted = {
        "mean_baseline": mean_baseline,
        "linreg": linreg,
        "ridge": ridge_search.best_estimator_,
        "ridge_search": ridge_search,
    }
    return table, fitted
