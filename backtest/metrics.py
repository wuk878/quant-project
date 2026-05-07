"""
Shared backtest metrics helpers.
Eliminates duplication between factor_decile_backtest and backtest_institutional.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import pandas as pd

from config import (
    INDUSTRY_MAX_WEIGHT,
    SLIPPAGE_LARGE_CAP_BASE,
    SLIPPAGE_LARGE_CAP_THRESHOLD,
    SLIPPAGE_MAX,
    SLIPPAGE_MID_CAP_BASE,
    SLIPPAGE_MID_CAP_THRESHOLD,
    SLIPPAGE_MIN,
    SLIPPAGE_SMALL_CAP_BASE,
    STOCK_MAX_WEIGHT,
    TURNOVER_MAX,
    TURNOVER_MIN,
)

logger = logging.getLogger(__name__)


# ── Column name constants ──────────────────────────────────────────────────────
COL_DATE = "date"
COL_CODE = "code"
COL_PRED_RETURN = "pred_return"
COL_Y = "y"
COL_INDUSTRY = "industry"
COL_MARKET_CAP = "market_cap"

BACKTEST_REQUIRED_COLS = [COL_DATE, COL_CODE, COL_PRED_RETURN, COL_Y, COL_INDUSTRY]


class BacktestResult(NamedTuple):
    nav_net: pd.Series
    daily_net_ret: pd.Series
    ann_ret: float
    sharpe: float
    mdd: float
    ic: float
    ic_ir: float


# ── Data preparation ───────────────────────────────────────────────────────────
def prepare_backtest_input(
    df: pd.DataFrame, required_cols: list[str] | None = None
) -> pd.DataFrame:
    if required_cols is None:
        required_cols = BACKTEST_REQUIRED_COLS
    df = df.copy()
    if COL_DATE in df.columns:
        df[COL_DATE] = pd.to_datetime(df[COL_DATE], errors="coerce")
    df = df.dropna(subset=[c for c in required_cols if c in df.columns])
    df = df.sort_values([COL_DATE, COL_CODE]).drop_duplicates(
        subset=[COL_DATE, COL_CODE], keep="last"
    )
    return df


# ── Turnover ───────────────────────────────────────────────────────────────────
def calc_daily_turnover(daily_pos: pd.Series) -> pd.Series:
    dates = daily_pos.index
    turnover_list = []
    for i in range(1, len(daily_pos)):
        prev, curr = daily_pos.iloc[i - 1], daily_pos.iloc[i]
        change = len(curr - prev) + len(prev - curr)
        turnover_list.append(change / max(len(curr), 1))
    return pd.Series([0.0] + turnover_list, index=dates)


# ── Slippage ───────────────────────────────────────────────────────────────────
def calc_real_slippage(turnover: float, cap: float) -> float:
    turnover = max(TURNOVER_MIN, min(float(turnover), TURNOVER_MAX))
    cap = max(0.0, float(cap))
    if cap == 0:
        logger.warning("滑点计算：市值为0，按小盘股处理")
        cap = 1e8

    if cap > SLIPPAGE_LARGE_CAP_THRESHOLD:
        slippage = SLIPPAGE_LARGE_CAP_BASE + turnover * SLIPPAGE_LARGE_CAP_BASE
    elif cap > SLIPPAGE_MID_CAP_THRESHOLD:
        slippage = SLIPPAGE_MID_CAP_BASE + turnover * SLIPPAGE_MID_CAP_BASE
    else:
        slippage = SLIPPAGE_SMALL_CAP_BASE + turnover * SLIPPAGE_SMALL_CAP_BASE

    return max(SLIPPAGE_MIN, min(slippage, SLIPPAGE_MAX))


def calc_daily_cost(
    dates: pd.Index,
    daily_turnover: pd.Series,
    source_df: pd.DataFrame,
    cost_rate: float,
    slippage: float,
    use_dynamic_slippage: bool,
) -> pd.Series:
    if use_dynamic_slippage and COL_MARKET_CAP in source_df.columns:
        cap_by_date = source_df.groupby(COL_DATE)[COL_MARKET_CAP].mean()
        daily_cost = []
        for i, date in enumerate(dates):
            if i == 0:
                daily_cost.append(0.0)
                continue
            avg_cap = cap_by_date.get(date, 0)
            dyn_slip = calc_real_slippage(daily_turnover.iloc[i], avg_cap)
            daily_cost.append(daily_turnover.iloc[i] * (cost_rate + dyn_slip))
        return pd.Series(daily_cost, index=dates)
    else:
        return daily_turnover * (cost_rate + slippage)


# ── Performance metrics ────────────────────────────────────────────────────────
def calc_performance_metrics(
    daily_net_ret: pd.Series, nav_net: pd.Series
) -> dict:
    n = len(nav_net)
    ann_ret = (nav_net.iloc[-1] ** (252 / n)) - 1 if n > 0 else 0.0
    vol = daily_net_ret.std() * np.sqrt(252) if len(daily_net_ret) > 0 else 0.0
    sharpe = ann_ret / vol if vol != 0 else 0.0
    peak = nav_net.cummax()
    mdd = ((nav_net - peak) / peak).min() if n > 0 else 0.0
    return {"ann_ret": ann_ret, "vol": vol, "sharpe": sharpe, "mdd": mdd}


# ── IC calculation ─────────────────────────────────────────────────────────────
def calc_ic(ic_series: pd.Series) -> tuple[float, float]:
    ic_series = ic_series.dropna()
    ic = ic_series.mean() if len(ic_series) > 0 else 0.0
    ic_ir = (
        ic / ic_series.std()
        if len(ic_series) > 1 and ic_series.std() != 0
        else 0.0
    )
    return ic, ic_ir


def calc_ic_from_df(df: pd.DataFrame) -> tuple[float, float]:
    ic_series = df.groupby(COL_DATE).apply(
        lambda x: x[COL_PRED_RETURN].corr(x[COL_Y])
    )
    return calc_ic(ic_series)


# ── Position weight control ────────────────────────────────────────────────────
def weight_control(
    df: pd.DataFrame,
    stock_max_weight: float = STOCK_MAX_WEIGHT,
    industry_max_weight: float = INDUSTRY_MAX_WEIGHT,
) -> pd.DataFrame:
    df = df.copy()
    if df.empty or COL_PRED_RETURN not in df.columns:
        return df

    df["weight"] = df[COL_PRED_RETURN].rank(pct=True)

    if COL_INDUSTRY in df.columns:
        industry_weights = df.groupby(COL_INDUSTRY)["weight"].transform("sum")
        if (industry_weights > industry_max_weight).any():
            df["weight"] = df.groupby(COL_INDUSTRY)["weight"].transform(
                lambda x: x / x.sum() * industry_max_weight
            )

    df["weight"] = df["weight"].clip(0, stock_max_weight)
    total = df["weight"].sum()
    if total > 0:
        df["weight"] = df["weight"] / total
    return df
