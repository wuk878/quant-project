"""
Factor backtest module.
Includes:
- Industry-neutral decile backtest
- Industry-neutral top selection
- Institutional backtest with turnover, slippage, and fee costs
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest.metrics import (
    COL_CODE,
    COL_DATE,
    COL_INDUSTRY,
    COL_MARKET_CAP,
    COL_PRED_RETURN,
    COL_Y,
    BacktestResult,
    calc_daily_cost,
    calc_daily_turnover,
    calc_ic_from_df,
    calc_performance_metrics,
    prepare_backtest_input,
    weight_control,
)

logger = logging.getLogger(__name__)

# Re-export for backward compatibility
__all__ = [
    "weight_control",
    "calc_real_slippage",
    "factor_decile_backtest",
    "select_top_with_ind_neutral",
    "backtest_institutional",
]


# Keep original function available for direct callers
def calc_real_slippage(turnover, cap):
    from backtest.metrics import calc_real_slippage as _calc

    return _calc(turnover, cap)


# ------------------------------------------------------------------------------
# 分层回测
# ------------------------------------------------------------------------------
def factor_decile_backtest(
    df_pred: pd.DataFrame,
    quantile: int = 10,
    cost_rate: float = 0.0003,
    slippage: float = 0.001,
    use_dynamic_slippage: bool = True,
    plot: bool = True,
    save_plot_path: str | None = None,
    save_table_path: str | None = None,
) -> Tuple[Dict[int, dict], pd.DataFrame]:
    df = prepare_backtest_input(df_pred)
    if df.empty:
        return {}, pd.DataFrame()

    # 行业中性分层：每日每行业内按预测收益排名分组
    def neutral_rank(day_df: pd.DataFrame) -> pd.DataFrame:
        def ind_group(ind_df: pd.DataFrame) -> pd.DataFrame:
            ranks = ind_df[COL_PRED_RETURN].rank(pct=True, method="first")
            ind_df = ind_df.copy()
            ind_df["group"] = pd.qcut(
                ranks, quantile, labels=False, duplicates="drop"
            ).fillna(0)
            return ind_df

        return day_df.groupby(COL_INDUSTRY, group_keys=False).apply(ind_group)

    df = df.groupby(COL_DATE, group_keys=False).apply(neutral_rank)
    df["group"] = df["group"].astype(int)

    group_results: Dict[int, dict] = {}
    table_rows = []

    for g in range(quantile):
        df_g = df[df["group"] == g].copy()

        if df_g.empty:
            empty_series = pd.Series(dtype=float)
            group_results[g] = {
                "daily_net_ret": empty_series,
                "nav_net": empty_series,
                "ann_ret": 0.0,
                "sharpe": 0.0,
                "mdd": 0.0,
                "ic": 0.0,
                "ic_ir": 0.0,
                "turnover": 0.0,
            }
            table_rows.append(
                {
                    "group": g,
                    "ann_ret": 0.0,
                    "sharpe": 0.0,
                    "mdd": 0.0,
                    "ic": 0.0,
                    "ic_ir": 0.0,
                    "turnover": 0.0,
                }
            )
            continue

        daily_gross_ret = df_g.groupby(COL_DATE)[COL_Y].mean().sort_index()
        dates = daily_gross_ret.index

        daily_pos = df_g.groupby(COL_DATE)[COL_CODE].apply(set).sort_index()
        daily_turnover = calc_daily_turnover(daily_pos)
        daily_cost = calc_daily_cost(
            dates, daily_turnover, df_g, cost_rate, slippage, use_dynamic_slippage
        )
        daily_net_ret = daily_gross_ret - daily_cost
        nav_net = (1 + daily_net_ret).cumprod()

        perf = calc_performance_metrics(daily_net_ret, nav_net)
        avg_daily_turn = daily_turnover.mean() if len(daily_turnover) > 0 else 0.0

        ic, ic_ir = calc_ic_from_df(df_g)

        group_results[g] = {
            "daily_net_ret": daily_net_ret,
            "nav_net": nav_net,
            "ann_ret": perf["ann_ret"],
            "sharpe": perf["sharpe"],
            "mdd": perf["mdd"],
            "ic": ic,
            "ic_ir": ic_ir,
            "turnover": avg_daily_turn,
        }
        table_rows.append(
            {
                "group": g,
                "ann_ret": perf["ann_ret"],
                "sharpe": perf["sharpe"],
                "mdd": perf["mdd"],
                "ic": ic,
                "ic_ir": ic_ir,
                "turnover": avg_daily_turn,
            }
        )

    perf_df = pd.DataFrame(table_rows).sort_values("group")

    logger.info("=" * 70)
    logger.info("               分层回测结果")
    logger.info("=" * 70)
    logger.info(
        f"{'组':<4}{'年化收益(净)':<12}{'夏普':<8}{'最大回撤':<12}{'IC':<10}{'日均换手率':<10}"
    )
    logger.info("-" * 70)
    for _, row in perf_df.iterrows():
        logger.info(
            f"{int(row['group']):<4}"
            f"{row['ann_ret']:<12.2%}"
            f"{row['sharpe']:<8.2f}"
            f"{row['mdd']:<12.2%}"
            f"{row['ic']:<10.4f}"
            f"{row['turnover']:<10.2%}"
        )
    logger.info("=" * 70)

    if save_table_path:
        os.makedirs(os.path.dirname(save_table_path), exist_ok=True)
        perf_df.to_csv(save_table_path, index=False, encoding="utf-8-sig")

    if plot:
        plt.figure(figsize=(14, 7))
        for g in range(quantile):
            nav = group_results.get(g, {}).get("nav_net", pd.Series(dtype=float))
            if len(nav) > 0:
                plt.plot(nav.index, nav.values, label=f"组{g}", linewidth=1.5)
        plt.title("分层净净值曲线（扣除手续费+滑点）", fontsize=14)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        if save_plot_path:
            os.makedirs(os.path.dirname(save_plot_path), exist_ok=True)
            plt.savefig(save_plot_path, dpi=150)
        plt.close()

    return group_results, perf_df


# ------------------------------------------------------------------------------
# 行业中性选股
# ------------------------------------------------------------------------------
def select_top_with_ind_neutral(day_df: pd.DataFrame, quantile: float = 0.2) -> pd.DataFrame:
    return (
        day_df.groupby(COL_INDUSTRY, group_keys=False)
        .apply(lambda g: g.nlargest(max(1, int(len(g) * quantile)), COL_PRED_RETURN))
        .reset_index(level=0, drop=True)
    )


# ------------------------------------------------------------------------------
# 机构级完整回测
# ------------------------------------------------------------------------------
def backtest_institutional(
    selected: pd.DataFrame,
    df_pred: pd.DataFrame | None = None,
    cost_rate: float = 0.0003,
    slippage: float = 0.001,
    use_dynamic_slippage: bool = True,
    plot: bool = True,
    save_plot_path: str | None = None,
    save_table_path: str | None = None,
) -> Tuple[pd.Series, pd.Series, float, float, float, float, float]:
    if selected.empty:
        empty = pd.Series(dtype=float)
        return empty, empty, 0.0, 0.0, 0.0, 0.0, 0.0

    selected = prepare_backtest_input(selected, required_cols=[COL_DATE, COL_CODE, COL_Y])

    # 加权收益：如果存在 weight 列则使用加权，否则等权
    if "weight" in selected.columns:
        daily_gross_ret = selected.groupby(COL_DATE).apply(
            lambda x: (x[COL_Y] * x["weight"]).sum()
        ).sort_index()
    else:
        daily_gross_ret = selected.groupby(COL_DATE)[COL_Y].mean().sort_index()
    dates = daily_gross_ret.index

    daily_pos = selected.groupby(COL_DATE)[COL_CODE].apply(set).sort_index()
    daily_turnover = calc_daily_turnover(daily_pos)
    daily_cost = calc_daily_cost(
        dates, daily_turnover, selected, cost_rate, slippage, use_dynamic_slippage
    )

    daily_net_ret = daily_gross_ret - daily_cost
    nav_gross = (1 + daily_gross_ret).cumprod()
    nav_net = (1 + daily_net_ret).cumprod()

    perf = calc_performance_metrics(daily_net_ret, nav_net)
    ann_ret, vol, sharpe, mdd = perf["ann_ret"], perf["vol"], perf["sharpe"], perf["mdd"]

    avg_daily_turn = daily_turnover.mean() if len(daily_turnover) > 0 else 0.0
    ann_turnover = avg_daily_turn * 252
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0.0

    win_rate = (daily_net_ret > 0).sum() / len(daily_net_ret) if len(daily_net_ret) > 0 else 0.0
    profit_days = daily_net_ret[daily_net_ret > 0]
    loss_days = daily_net_ret[daily_net_ret < 0]
    avg_profit = profit_days.mean() if len(profit_days) > 0 else 0.0
    avg_loss = loss_days.mean() if len(loss_days) > 0 else 0.0
    profit_loss_ratio = abs(avg_profit / avg_loss) if avg_loss != 0 else 0.0

    try:
        yearly_return = nav_net.resample("Y").last() / nav_net.resample("Y").first() - 1
    except Exception:
        yearly_return = pd.Series(dtype=float)

    ic, ic_ir = calc_ic_from_df(df_pred if df_pred is not None else selected)

    logger.info("=" * 50)
    logger.info("        机构级多因子策略 完整回测结果")
    logger.info("=" * 50)
    logger.info(f"年化收益(净)   : {ann_ret:.2%}")
    logger.info(f"年化波动率     : {vol:.2%}")
    logger.info(f"夏普比率       : {sharpe:.2f}")
    logger.info(f"最大回撤       : {mdd:.2%}")
    logger.info(f"卡玛比率       : {calmar:.2f}")
    logger.info(f"胜率           : {win_rate:.2%}")
    logger.info(f"盈亏比         : {profit_loss_ratio:.2f}")
    logger.info(f"日均换手率     : {avg_daily_turn:.2%}")
    logger.info(f"年化换手率     : {ann_turnover:.2%}")
    logger.info(f"IC 均值        : {ic:.4f}")
    logger.info(f"IC_IR          : {ic_ir:.2f}")
    logger.info(f"单边手续费     : {cost_rate:.2%}")
    logger.info(f"单边滑点       : {slippage:.2%}")
    logger.info("=" * 50)

    if len(yearly_return) > 0:
        logger.info("年度收益：")
        for y, r in yearly_return.items():
            logger.info(f"{y.year} 年 : {r:.2%}")
        logger.info("=" * 50)

    perf_table = pd.DataFrame(
        {
            "ann_ret": [ann_ret],
            "vol": [vol],
            "sharpe": [sharpe],
            "mdd": [mdd],
            "calmar": [calmar],
            "win_rate": [win_rate],
            "profit_loss_ratio": [profit_loss_ratio],
            "avg_daily_turnover": [avg_daily_turn],
            "ann_turnover": [ann_turnover],
            "ic": [ic],
            "ic_ir": [ic_ir],
            "cost_rate": [cost_rate],
            "slippage": [slippage],
        }
    )

    if save_table_path:
        os.makedirs(os.path.dirname(save_table_path), exist_ok=True)
        perf_table.to_csv(save_table_path, index=False, encoding="utf-8-sig")

    if plot:
        plt.figure(figsize=(12, 6))
        nav_net.plot(label="净净值（扣除成本）", linewidth=2)
        nav_gross.plot(label="毛净值（未扣成本）", linewidth=1.5, alpha=0.6)
        plt.title("机构级策略净值曲线", fontsize=14)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        if save_plot_path:
            os.makedirs(os.path.dirname(save_plot_path), exist_ok=True)
            plt.savefig(save_plot_path, dpi=150)
        plt.close()

    return nav_net, daily_net_ret, ann_ret, sharpe, mdd, ic, ic_ir
