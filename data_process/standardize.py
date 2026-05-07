"""
Cross-sectional rolling standardization.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.preprocessing import StandardScaler


LOGGER = logging.getLogger(__name__)


def rolling_standardize(df: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """
    Core logic preserved from user-provided implementation.

    For each date:
    - use history with date < current date
    - tail(window)
    - if history < 60 rows, keep raw cleaned factors
    - else fit StandardScaler on history and transform current date
    """
    df = df.sort_values(["date", "code"]).copy()
    features = ["PE_clean", "PB_clean", "ROE_clean"]

    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for rolling standardization: {missing}")

    scaler = StandardScaler()
    dates = df["date"].dropna().sort_values().unique()
    result = []

    for date in dates:
        history = df[df["date"] < date].tail(window)
        current = df[df["date"] == date].copy()

        if len(history) < 60:
            current[[f"{f}_std" for f in features]] = current[features]
        else:
            history_fit = history[features].dropna()
            if len(history_fit) < 60:
                current[[f"{f}_std" for f in features]] = current[features]
            else:
                scaler.fit(history_fit)
                current[[f"{f}_std" for f in features]] = scaler.transform(current[features])

        result.append(current)

    out = pd.concat(result).reset_index(drop=True) if result else df
    LOGGER.info("Rolling standardization done: rows=%s", len(out))
    return out
