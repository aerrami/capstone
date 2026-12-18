"""Module 24 ensemble models: Random Forest and Gradient Boosting.

Built on the same feature pipeline as the Ridge baseline in :mod:`coldhollow.models`
so direct comparison is honest. Geographic-holdout (leave-one-county-out) cross-
validation is in :func:`leave_one_county_out`.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from .features import CAT_FEATS, NUMERIC_FEATS, TARGET
from .models import RANDOM_STATE, make_preprocessor, report


def random_forest_pipeline(
    n_estimators: int = 500,
    max_depth: int | None = None,
    min_samples_leaf: int = 2,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """RandomForestRegressor wrapped in the standard preprocessor."""
    return Pipeline(
        [
            ("pre", make_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def gradient_boosting_pipeline(
    n_estimators: int = 500,
    learning_rate: float = 0.05,
    max_depth: int = 3,
    subsample: float = 0.9,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """GradientBoostingRegressor wrapped in the standard preprocessor."""
    return Pipeline(
        [
            ("pre", make_preprocessor()),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    subsample=subsample,
                    random_state=random_state,
                ),
            ),
        ]
    )


def compare_ensembles(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict]:
    """Train RF + GB on the same split as the Ridge baseline; return (table, fitted)."""
    rf = random_forest_pipeline().fit(X_train, y_train)
    gb = gradient_boosting_pipeline().fit(X_train, y_train)
    table = pd.DataFrame(
        [
            report("Random Forest", y_test, rf.predict(X_test)),
            report("Gradient Boosting", y_test, gb.predict(X_test)),
        ]
    )
    return table, {"random_forest": rf, "gradient_boosting": gb}


def feature_importances(fitted_pipeline: Pipeline) -> pd.DataFrame:
    """Return a DataFrame of (feature, importance), sorted descending.

    Reads impurity-based importances from the trained ensemble and labels them
    with the names produced by the ColumnTransformer (numeric + one-hot).
    """
    pre: object = fitted_pipeline.named_steps["pre"]
    model: object = fitted_pipeline.named_steps["model"]
    names = pre.get_feature_names_out()
    importances = model.feature_importances_
    out = pd.DataFrame({"feature": names, "importance": importances})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def leave_one_county_out(
    df: pd.DataFrame,
    pipeline_factory: Callable[[], Pipeline],
    numeric_feats: Iterable[str] = NUMERIC_FEATS,
    cat_feats: Iterable[str] = CAT_FEATS,
    target: str = TARGET,
    n_splits: int | None = None,
) -> pd.DataFrame:
    """GroupKFold CV where the group is County — a genuine geographic holdout.

    Returns per-fold metrics (RMSE_log, R2_log, MAE_$, MAPE_%) plus the list
    of counties held out in each fold.
    """
    X = df[list(numeric_feats) + list(cat_feats)]
    y = df[target]
    groups = df["County"]
    n_counties = groups.nunique()
    if n_splits is None:
        n_splits = min(n_counties, 10)

    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups=groups)):
        held = sorted(groups.iloc[te].unique().tolist())
        model = pipeline_factory().fit(X.iloc[tr], y.iloc[tr])
        y_pred = model.predict(X.iloc[te])
        metrics = report(f"fold_{fold}", y.iloc[te], y_pred)
        metrics["held_out_counties"] = ", ".join(held)
        metrics["n_test"] = len(te)
        rows.append(metrics)
    return pd.DataFrame(rows).rename(columns={"model": "fold"})
