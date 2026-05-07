"""
Performance analysis module:
- yearly and market-regime analysis
- factor decay analysis
- robustness checks
"""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import pandas as pd


# ------------------------------------------------------------------------------
# 【机构正版】分年度收益 + 分牛熊震荡分析（兼容你提供的代码）
# ------------------------------------------------------------------------------
def analyze_performance_by_period(
    nav: pd.Series,
    daily_ret: pd.Series,
    index_ret: pd.Series | None = None,
):
    """
    机构标准 · 分年度 + 分市场环境绩效分析
    直接使用回测输出的 nav_net 和 daily_ret
    """
    if nav.empty or daily_ret.empty:
        return pd.DataFrame(), None

    nav = nav.copy()
    daily_ret = daily_ret.copy()
    nav.index = pd.to_datetime(nav.index)
    daily_ret.index = pd.to_datetime(daily_ret.index)

    # ===================== 1. 分年度收益 =====================
    yearly_result = []
    for year in nav.index.year.unique():
        year_nav = nav[nav.index.year == year]
        year_ret = daily_ret[daily_ret.index.year == year]

        if len(year_nav) < 20:
            continue

        ann_ret = (year_nav.iloc[-1] / year_nav.iloc[0]) ** (252 / len(year_nav)) - 1
        ann_vol = year_ret.std() * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol != 0 else np.nan

        yearly_result.append(
            {
                "年份": year,
                "年化收益": ann_ret,
                "年化波动": ann_vol,
                "夏普比率": sharpe,
            }
        )

    if yearly_result:
        yearly_df = pd.DataFrame(yearly_result).set_index("年份")
    else:
        yearly_df = pd.DataFrame(columns=["年化收益", "年化波动", "夏普比率"])

    # ===================== 2. 分市场环境（牛/熊/震荡） =====================
    env_df = None
    if index_ret is not None and len(index_ret) > 0:
        idx = index_ret.copy()
        idx.index = pd.to_datetime(idx.index)
        idx = idx.sort_index().reindex(daily_ret.index).ffill().fillna(0)

        roll_120 = idx.rolling(120).sum()
        bull = roll_120 > 0.15
        bear = roll_120 < -0.10
        shock = ~bull & ~bear

        env_result = []
        for name, mask in {"牛市": bull, "熊市": bear, "震荡市": shock}.items():
            ret_env = daily_ret[mask]
            if ret_env.empty:
                ann_ret_env = np.nan
                vol_env = np.nan
                sharpe_env = np.nan
            else:
                ann_ret_env = ret_env.mean() * 252
                vol_env = ret_env.std() * np.sqrt(252)
                sharpe_env = ann_ret_env / vol_env if vol_env != 0 else np.nan

            env_result.append(
                {
                    "市场环境": name,
                    "年化收益": ann_ret_env,
                    "年化波动": vol_env,
                    "夏普比率": sharpe_env,
                }
            )
        env_df = pd.DataFrame(env_result).set_index("市场环境")

    # ===================== 打印输出 =====================
    print("=" * 65)
    print("【机构版 · 分年度绩效】")
    print("-" * 65)
    if not yearly_df.empty:
        print_df = yearly_df.copy()
        print_df["年化收益"] = print_df["年化收益"].apply(lambda x: f"{x:.2%}")
        print_df["年化波动"] = print_df["年化波动"].apply(lambda x: f"{x:.2%}")
        print_df["夏普比率"] = print_df["夏普比率"].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "nan")
        print(print_df)
    else:
        print("无可用年度数据")

    if env_df is not None:
        print("\n【机构版 · 分市场环境绩效】")
        print("-" * 65)
        env_print = env_df.copy()
        env_print["年化收益"] = env_print["年化收益"].apply(lambda x: f"{x:.2%}" if pd.notna(x) else "nan")
        env_print["年化波动"] = env_print["年化波动"].apply(lambda x: f"{x:.2%}" if pd.notna(x) else "nan")
        env_print["夏普比率"] = env_print["夏普比率"].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "nan")
        print(env_print)
    print("=" * 65)

    return yearly_df, env_df


def analyze_by_market_cap(
    df_pred: pd.DataFrame,
    save_path: str | None = None,
) -> pd.DataFrame:
    """
    分市值组检验：大盘/中盘/小盘分组绩效
    :param df_pred: 包含market_cap的预测数据
    :return: 市值分组绩效表
    """
    import logging
    
    # 严格的市场数据检查
    if df_pred.empty:
        logging.warning("分市值组检验：输入数据为空")
        return pd.DataFrame()
    
    if 'market_cap' not in df_pred.columns:
        logging.warning("分市值组检验：market_cap字段缺失")
        return pd.DataFrame()
    
    if df_pred['market_cap'].isna().all():
        logging.warning("分市值组检验：market_cap字段全为空值")
        return pd.DataFrame()
    
    # 检查有效数据量
    valid_cap_data = df_pred['market_cap'].notna().sum()
    if valid_cap_data < 100:  # 至少需要100个有效市值数据
        logging.warning(f"分市值组检验：有效市值数据不足，仅有{valid_cap_data}个")
        return pd.DataFrame()
    
    df = df_pred.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date', 'code', 'market_cap'])
    
    # 按市值分三组：大盘、中盘、小盘
    cap_groups = []
    for date, day_df in df.groupby('date'):
        # 按当日市值分位数分组
        day_df = day_df.copy()
        day_df['cap_quantile'] = day_df['market_cap'].rank(pct=True)
        
        # 大盘股：市值前30%
        large_cap = day_df[day_df['cap_quantile'] > 0.7]
        # 中盘股：市值中间40%
        mid_cap = day_df[(day_df['cap_quantile'] > 0.3) & (day_df['cap_quantile'] <= 0.7)]
        # 小盘股：市值后30%
        small_cap = day_df[day_df['cap_quantile'] <= 0.3]
        
        for group_name, group_df in [('大盘股', large_cap), ('中盘股', mid_cap), ('小盘股', small_cap)]:
            if not group_df.empty:
                avg_ret = group_df['y'].mean() if 'y' in group_df.columns else np.nan
                cap_groups.append({
                    'date': date,
                    'cap_group': group_name,
                    'return': avg_ret,
                    'count': len(group_df)
                })
    
    if not cap_groups:
        return pd.DataFrame()
    
    cap_group_df = pd.DataFrame(cap_groups)
    
    # 计算每组绩效
    results = []
    for group_name in ['大盘股', '中盘股', '小盘股']:
        group_data = cap_group_df[cap_group_df['cap_group'] == group_name]
        if group_data.empty:
            continue
        
        daily_ret = group_data.groupby('date')['return'].mean().sort_index()
        if len(daily_ret) < 20:
            continue
        
        ann_ret = daily_ret.mean() * 252
        ann_vol = daily_ret.std() * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol != 0 else np.nan
        
        results.append({
            '市值组': group_name,
            '年化收益': ann_ret,
            '年化波动': ann_vol,
            '夏普比率': sharpe,
            '样本天数': len(daily_ret)
        })
    
    cap_result_df = pd.DataFrame(results)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cap_result_df.to_csv(save_path, index=False, encoding='utf-8-sig')
    
    return cap_result_df


def analyze_by_industry(
    df_pred: pd.DataFrame,
    save_path: str | None = None,
) -> pd.DataFrame:
    """
    分行业有效性检验：确保策略不依赖单一行业
    :param df_pred: 包含industry的预测数据
    :return: 行业分组绩效表
    """
    if df_pred.empty or 'industry' not in df_pred.columns:
        return pd.DataFrame()
    
    df = df_pred.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date', 'code', 'industry'])
    
    # 按行业分组计算每日收益
    industry_returns = []
    for date, day_df in df.groupby('date'):
        industry_ret = day_df.groupby('industry')['y'].mean()
        for industry, ret in industry_ret.items():
            industry_returns.append({
                'date': date,
                'industry': industry,
                'return': ret
            })
    
    if not industry_returns:
        return pd.DataFrame()
    
    industry_df = pd.DataFrame(industry_returns)
    
    # 计算每个行业的绩效
    results = []
    for industry in industry_df['industry'].unique():
        industry_data = industry_df[industry_df['industry'] == industry]
        if len(industry_data) < 20:
            continue
        
        daily_ret = industry_data.groupby('date')['return'].mean().sort_index()
        ann_ret = daily_ret.mean() * 252
        ann_vol = daily_ret.std() * np.sqrt(252)
        sharpe = ann_ret / ann_vol if ann_vol != 0 else np.nan
        
        # 计算有效天数（收益为正的天数）
        win_rate = (daily_ret > 0).sum() / len(daily_ret)
        
        results.append({
            '行业': industry,
            '年化收益': ann_ret,
            '年化波动': ann_vol,
            '夏普比率': sharpe,
            '胜率': win_rate,
            '样本天数': len(daily_ret)
        })
    
    industry_result_df = pd.DataFrame(results).sort_values('年化收益', ascending=False)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        industry_result_df.to_csv(save_path, index=False, encoding='utf-8-sig')
    
    return industry_result_df


def parameter_sensitivity_analysis(
    df_pred: pd.DataFrame,
    output_dir: str | None = None,
) -> pd.DataFrame:
    """
    参数敏感性检验：训练窗口、alpha正则参数小幅变动
    :param df_pred: 预测数据
    :return: 参数敏感性结果表
    """
    if df_pred.empty:
        return pd.DataFrame()
    
    from model.rolling_train import rolling_train
    
    rows = []
    
    # 训练窗口敏感性
    for window in [180, 252, 360]:
        try:
            df_pred_window = rolling_train(df_pred, train_window=window)
            if not df_pred_window.empty:
                # 计算IC和绩效
                ic_series = df_pred_window.groupby('date').apply(
                    lambda x: x['pred_return'].corr(x['y']) if 'y' in x.columns else np.nan
                ).dropna()
                ic = ic_series.mean() if len(ic_series) > 0 else np.nan
                ic_ir = ic / ic_series.std() if len(ic_series) > 1 and ic_series.std() != 0 else np.nan
                
                rows.append({
                    '参数类型': '训练窗口',
                    '参数值': window,
                    'IC': ic,
                    'IC_IR': ic_ir,
                    '样本天数': len(ic_series)
                })
        except Exception as e:
            print(f"训练窗口{window}敏感性分析失败: {e}")
    
    sensitivity_df = pd.DataFrame(rows)
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        sensitivity_df.to_csv(os.path.join(output_dir, 'parameter_sensitivity.csv'), index=False, encoding='utf-8-sig')
    
    return sensitivity_df


def factor_decay_analysis(
    df_pred: pd.DataFrame,
    horizons: Iterable[int] = (1, 5, 10, 20),
    save_path: str | None = None,
) -> pd.DataFrame:
    """Factor decay analysis based on multi-horizon IC."""
    if df_pred.empty:
        return pd.DataFrame(columns=["horizon", "ic", "ic_ir"])

    df = df_pred.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "code", "pred_return"]).sort_values(["code", "date"])

    rows = []
    for h in horizons:
        col = f"fwd_ret_{h}"
        if "close" in df.columns:
            df[col] = df.groupby("code")["close"].shift(-h) / df["close"] - 1
        elif h == 1 and "y" in df.columns:
            df[col] = df["y"]
        else:
            df[col] = np.nan

        ic_series = df.groupby("date").apply(lambda x: x["pred_return"].corr(x[col]))
        ic_series = ic_series.dropna()
        ic = ic_series.mean() if len(ic_series) > 0 else np.nan
        ic_ir = ic / ic_series.std() if len(ic_series) > 1 and ic_series.std() != 0 else np.nan
        rows.append({"horizon": h, "ic": ic, "ic_ir": ic_ir})

    decay_df = pd.DataFrame(rows)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        decay_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    return decay_df


def run_robustness_tests(
    df_pred_oos: pd.DataFrame,
    output_dir: str | None = None,
) -> pd.DataFrame:
    """Run robustness checks on cost assumptions and decile settings."""
    if df_pred_oos.empty:
        return pd.DataFrame()

    from backtest.factor_backtest import (
        backtest_institutional,
        factor_decile_backtest,
        select_top_with_ind_neutral,
    )

    rows = []

    # Cost sensitivity
    for cost_rate, slippage in [(0.0002, 0.0005), (0.0003, 0.0010), (0.0005, 0.0015)]:
        selected = (
            df_pred_oos.groupby("date", group_keys=False)
            .apply(select_top_with_ind_neutral)
            .reset_index(level=0, drop=True)
            .reset_index(drop=True)
        )

        nav, daily_ret, ann_ret, sharpe, mdd, ic, ic_ir = backtest_institutional(
            selected,
            df_pred=df_pred_oos,
            cost_rate=cost_rate,
            slippage=slippage,
            plot=False,
        )
        rows.append(
            {
                "test": "cost_sensitivity",
                "param": f"fee={cost_rate},slippage={slippage}",
                "ann_ret": ann_ret,
                "sharpe": sharpe,
                "mdd": mdd,
                "ic": ic,
                "ic_ir": ic_ir,
            }
        )

    # Quantile sensitivity
    for q in [5, 10, 15]:
        group_results, _ = factor_decile_backtest(
            df_pred_oos,
            quantile=q,
            cost_rate=0.0003,
            slippage=0.001,
            plot=False,
        )
        if not group_results:
            continue
        top = group_results.get(q - 1, {})
        bot = group_results.get(0, {})
        top_ann = top.get("ann_ret", np.nan)
        bot_ann = bot.get("ann_ret", np.nan)
        spread = top_ann - bot_ann if pd.notna(top_ann) and pd.notna(bot_ann) else np.nan

        rows.append(
            {
                "test": "quantile_sensitivity",
                "param": f"quantile={q}",
                "ann_ret": spread,
                "sharpe": np.nan,
                "mdd": np.nan,
                "ic": np.nan,
                "ic_ir": np.nan,
            }
        )

    robust_df = pd.DataFrame(rows)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        robust_df.to_csv(os.path.join(output_dir, "robustness_checks.csv"), index=False, encoding="utf-8-sig")
    return robust_df
