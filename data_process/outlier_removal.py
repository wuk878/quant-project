"""
Outlier removal toolkit for production cleaning pipeline.

This module intentionally focuses on outlier handling only.
The main cleaning workflow should call `remove_outliers` after
base cleaning, financial alignment, inf-to-NaN conversion, and key-field dropna.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


def _build_mask_and_bounds(series: pd.Series, method: str, n: float) -> Tuple[pd.Series, float, float]:
    """Return outlier mask and lower/upper bounds for one numeric series."""
    valid = series.dropna()
    if valid.empty or valid.nunique(dropna=True) <= 1:
        return pd.Series(False, index=series.index), np.nan, np.nan

    if method == "mad":
        median = valid.median()
        mad = np.median(np.abs(valid - median))
        if mad == 0 or np.isnan(mad):
            return pd.Series(False, index=series.index), np.nan, np.nan
        lower = float(median - n * 1.4826 * mad)
        upper = float(median + n * 1.4826 * mad)
    else:
        mean = valid.mean()
        std = valid.std()
        if std == 0 or np.isnan(std):
            return pd.Series(False, index=series.index), np.nan, np.nan
        lower = float(mean - n * std)
        upper = float(mean + n * std)

    mask = (series < lower) | (series > upper)
    mask = mask.fillna(False)
    return mask, lower, upper


def _apply_replace(
    series: pd.Series,
    mask: pd.Series,
    replace: str,
    lower: float,
    upper: float,
) -> pd.Series:
    """Apply outlier replacement policy."""
    base = series.copy()
    if not mask.any():
        return base

    if replace == "clip":
        if np.isnan(lower) or np.isnan(upper):
            return base
        return base.clip(lower=lower, upper=upper)

    if replace == "median":
        med = base[~mask].median()
        return base.mask(mask, med)

    return base.mask(mask, np.nan)


def _plot_histogram_if_needed(
    before: pd.Series,
    after: pd.Series,
    field_name: str,
    enable_plot: bool,
    plot_dir: Optional[str],
    logger: logging.Logger,
) -> None:
    """Plot histogram only when requested; keep matplotlib optional."""
    if not enable_plot:
        return

    try:
        import matplotlib.pyplot as plt

        if plot_dir:
            os.makedirs(plot_dir, exist_ok=True)

        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.hist(before.dropna(), bins=50, alpha=0.8)
        plt.title(f"{field_name} before")

        plt.subplot(1, 2, 2)
        plt.hist(after.dropna(), bins=50, alpha=0.8)
        plt.title(f"{field_name} after")

        plt.tight_layout()
        if plot_dir:
            safe_name = field_name.replace("/", "_").replace("\\", "_")
            plt.savefig(os.path.join(plot_dir, f"{safe_name}_hist.png"))
        plt.close()
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to draw histogram for %s: %s", field_name, exc)


def remove_outliers(
    df: pd.DataFrame,
    columns: Iterable[str],
    method: str = "mad",
    n: float = 3.0,
    plot: bool = False,
    plot_dir: Optional[str] = None,
    inplace: bool = False,
    groupby: Optional[Union[str, List[str]]] = None,
    replace: str = "clip",
    logger: Optional[logging.Logger] = None,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, pd.Series], pd.DataFrame]:
    """
    Remove outliers for selected columns.

    Args:
        df: Input table.
        columns: Target numeric columns.
        method: "mad" or "3sigma".
        n: Threshold multiplier.
        plot: Whether to draw before/after histograms.
        plot_dir: Histogram output directory.
        inplace: Modify input df in place.
        groupby: Optional group key(s), e.g. "trade_date".
        replace: "nan", "clip", or "median".
        logger: Optional logger.
        verbose: Print per-column progress.

    Returns:
        cleaned_df, outlier_mask_dict, outlier_stats_df
    """
    if method not in {"mad", "3sigma"}:
        raise ValueError("method must be 'mad' or '3sigma'")
    if replace not in {"nan", "clip", "median"}:
        raise ValueError("replace must be 'nan', 'clip', or 'median'")

    log = logger or logging.getLogger(__name__)
    df_out = df if inplace else df.copy()

    requested_cols = list(columns)
    valid_cols = [c for c in requested_cols if c in df_out.columns]
    if not valid_cols:
        stats_df = pd.DataFrame(columns=["field", "group", "count", "outlier_count", "outlier_ratio", "lower", "upper"])
        return df_out, {}, stats_df

    for col in valid_cols:
        df_out[col] = pd.to_numeric(df_out[col], errors="coerce")

    df_out[valid_cols] = df_out[valid_cols].replace([np.inf, -np.inf], np.nan)

    outlier_masks: Dict[str, pd.Series] = {
        col: pd.Series(False, index=df_out.index) for col in valid_cols
    }
    stats_rows: List[dict] = []

    def process_slice(indexer: pd.Index, group_label: Optional[Union[str, tuple]]) -> None:
        for col in valid_cols:
            s = df_out.loc[indexer, col].astype(float)
            s_before = s.copy()
            mask, lower, upper = _build_mask_and_bounds(s, method=method, n=n)
            s_after = _apply_replace(s, mask, replace=replace, lower=lower, upper=upper)

            df_out.loc[indexer, col] = s_after
            outlier_masks[col].loc[indexer] = mask

            outlier_count = int(mask.sum())
            count = int(s_before.count())
            ratio = float(outlier_count / count) if count > 0 else 0.0
            stats_rows.append(
                {
                    "field": col,
                    "group": group_label,
                    "count": count,
                    "outlier_count": outlier_count,
                    "outlier_ratio": ratio,
                    "lower": lower,
                    "upper": upper,
                }
            )

            if verbose:
                log.info(
                    "Outlier processed field=%s group=%s method=%s replace=%s count=%s outlier=%s ratio=%.6f",
                    col,
                    group_label,
                    method,
                    replace,
                    count,
                    outlier_count,
                    ratio,
                )

            plot_name = f"{col}_{group_label}" if group_label is not None else col
            _plot_histogram_if_needed(s_before, s_after, plot_name, plot, plot_dir, log)

    if groupby is None:
        process_slice(df_out.index, None)
    else:
        grouped = df_out.groupby(groupby, dropna=False, sort=False)
        for keys, group in grouped:
            process_slice(group.index, keys)

    stats_df = pd.DataFrame(stats_rows)
    if verbose and not stats_df.empty:
        log.info("Outlier stats summary rows=%s", len(stats_df))

    return df_out, outlier_masks, stats_df


def main() -> None:
    """Simple local demo; production should call remove_outliers from cleaning pipeline."""
    np.random.seed(42)
    data = pd.DataFrame(
        {
            "trade_date": ["2024-01-01"] * 10 + ["2024-01-02"] * 10,
            "code": [f"00000{i}.SZ" for i in range(20)],
            "pe_ttm": list(np.random.normal(20, 3, 19)) + [200],
            "pb_lf": list(np.random.normal(2, 0.3, 19)) + [20],
        }
    )

    cleaned, _, stats = remove_outliers(
        data,
        columns=["pe_ttm", "pb_lf"],
        method="mad",
        groupby="trade_date",
        replace="clip",
        verbose=True,
    )
    print(cleaned.head())
    print(stats.head())


if __name__ == "__main__":
    main()
