"""
Full-style neutralization module.
Industry + market cap + volatility + momentum neutralization via Ridge residuals.
"""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


LOGGER = logging.getLogger(__name__)


def neutralize_full(df: pd.DataFrame, factor_col: str) -> pd.Series:
    """
    Institutional full-style neutralization.

    Core logic is preserved from user-provided implementation:
    - per date group
    - Ridge(alpha=1.0)
    - residual = y - model.predict(X)
    - X includes log(market_cap), volatility, momentum, industry dummies
    """

    def _neutralize(group: pd.DataFrame) -> pd.Series:
        group = group.copy()
        # Keep original formula but add minimal validity guard.
        valid_mask = (
            group[factor_col].notna()
            & group["industry"].notna()
            & group["market_cap"].notna()
            & group["volatility"].notna()
            & group["momentum"].notna()
            & (group["market_cap"] > 0)
        )

        if valid_mask.sum() < 5:
            return pd.Series(np.nan, index=group.index, dtype=float)

        fit_df = group.loc[valid_mask].copy()
        industry_dummies = pd.get_dummies(fit_df["industry"], prefix="ind")
        X = pd.concat(
            [
                np.log(fit_df["market_cap"]),
                fit_df["volatility"],
                fit_df["momentum"],
                industry_dummies,
            ],
            axis=1,
        )
        y = fit_df[factor_col]

        model = Ridge(alpha=1.0)
        model.fit(X, y)
        resid = y - model.predict(X)

        out = pd.Series(np.nan, index=group.index, dtype=float)
        out.loc[fit_df.index] = resid
        return out

    return df.groupby("date", group_keys=False).apply(_neutralize).reset_index(level=0, drop=True)


def apply_full_neutralization(df: pd.DataFrame, factor_cols: Iterable[str] = ("PE", "PB", "ROE")) -> pd.DataFrame:
    """Apply neutralization for all target factors and append *_clean columns."""
    out = df.copy()
    required_cols = {"date", "industry", "market_cap", "volatility", "momentum"}
    missing_required = [c for c in required_cols if c not in out.columns]
    if missing_required:
        raise ValueError(f"Missing required style columns for neutralization: {missing_required}")

    for col in factor_cols:
        if col not in out.columns:
            raise ValueError(f"Missing factor column: {col}")
        clean_col = f"{col}_clean"
        LOGGER.info("Neutralizing factor %s -> %s", col, clean_col)
        out[clean_col] = neutralize_full(out, col)

    return out
