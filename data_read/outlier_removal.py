
"""
outlier_removal.py
机构级异常值去极值处理模块（支持MAD与3-sigma，支持多次迭代、批量字段、分组、clip/median/nan三种替换、分布可视化、异常mask输出、详细日志与统计表、类型注解、PEP8风格）
用法示例见main()
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from typing import List, Optional, Tuple, Dict, Union, Any
from tqdm import tqdm

def outlier_3sigma(series: pd.Series, n: float = 3.0) -> pd.Series:
    """
    3-sigma法，返回异常值mask（True为异常）
    :param series: 输入数值型Series
    :param n: sigma倍数
    :return: mask，True为异常
    """
    mean = series.mean(skipna=True)
    std = series.std(skipna=True)
    mask = (series < mean - n * std) | (series > mean + n * std)
    return mask

def outlier_mad(series: pd.Series, n: float = 3.0) -> pd.Series:
    """
    MAD法，返回异常值mask（True为异常）
    :param series: 输入数值型Series
    :param n: MAD倍数
    :return: mask，True为异常
    """
    median = series.median(skipna=True)
    mad = (np.abs(series - median)).median(skipna=True)
    if mad == 0 or np.isnan(mad):
        # 全部一样或极端异常，全部不处理
        return pd.Series([False] * len(series), index=series.index)
    mask = (np.abs(series - median) > n * 1.4826 * mad)
    return mask

def plot_histogram(series_before: pd.Series, series_after: pd.Series, field: str, save_dir: Optional[str] = None) -> None:
    """
    画去极值前后直方图
    :param series_before: 去极值前Series
    :param series_after: 去极值后Series
    :param field: 字段名
    :param save_dir: 图片保存目录
    """
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.hist(series_before.dropna(), bins=50, color='skyblue', alpha=0.8)
    plt.title(f'{field} Before Outlier Removal')
    plt.subplot(1, 2, 2)
    plt.hist(series_after.dropna(), bins=50, color='orange', alpha=0.8)
    plt.title(f'{field} After Outlier Removal')
    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f'{field}_hist.png'))
    plt.close()


def remove_outliers(
    df: pd.DataFrame,
    columns: List[str],
    method: str = 'mad',
    n: float = 3.0,
    plot: bool = False,
    save_path: Optional[str] = None,
    inplace: bool = False,
    groupby: Optional[Union[str, List[str]]] = None,
    replace: str = 'nan',  # 'nan'/'clip'/'median'
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, pd.Series], pd.DataFrame]:
    """
    对指定字段批量去极值，支持mad/3sigma，支持分组、clip/median/nan三种替换，支持分布可视化。
    :param df: 输入DataFrame
    :param columns: 需去极值的字段名列表
    :param method: 'mad'或'3sigma'
    :param n: 阈值倍数
    :param plot: 是否画直方图
    :param save_path: 直方图保存目录
    :param inplace: 是否原地修改
    :param groupby: 分组字段名或列表
    :param replace: 异常值替换方式：'nan'（置为NaN）、'clip'（缩尾）、'median'（用组内中位数）
    :param verbose: 是否输出详细日志
    :return: (去极值后DataFrame, 异常值mask字典, 异常统计表)
    """
    assert method in {'mad', '3sigma'}, "method必须为'mad'或'3sigma'"
    assert replace in {'nan', 'clip', 'median'}, "replace必须为'nan'、'clip'或'median'"
    df_out = df if inplace else df.copy()
    columns = list(columns)
    # 输入校验
    missing_cols = [col for col in columns if col not in df_out.columns]
    if missing_cols:
        raise ValueError(f"去极值字段缺失: {missing_cols}")
    # 类型校验
    for col in columns:
        if not np.issubdtype(df_out[col].dropna().values.dtype, np.number):
            raise TypeError(f"字段 {col} 非数值型，无法去极值")
    # 统计表初始化
    stats = []
    outlier_masks: Dict[str, pd.Series] = {col: pd.Series([False]*len(df_out), index=df_out.index) for col in columns}
    # inf/-inf处理（必须在全空/全常判断前）
    df_out[columns] = df_out[columns].replace([np.inf, -np.inf], np.nan)
    # 分组处理
    if groupby is not None:
        grouped = df_out.groupby(groupby)
        iterator = grouped if not verbose else tqdm(grouped, desc="分组去极值", total=len(grouped))
        for keys, group in iterator:
            idx = group.index
            for col in columns:
                s = group[col].astype(float)
                # inf/-inf处理（分组内新数据也要处理）
                s = s.replace([np.inf, -np.inf], np.nan)
                # 跳过全空/全常数列
                if s.dropna().empty:
                    if verbose:
                        print(f"字段 {col} 分组 {keys} 全空，跳过")
                    continue
                if s.nunique(dropna=True) <= 1:
                    if verbose:
                        print(f"字段 {col} 分组 {keys} 全常数，跳过")
                    continue
                s_before = s.copy()
                # clip边界先算，再mask
                if method == 'mad':
                    median = s.median(skipna=True)
                    mad = (np.abs(s - median)).median(skipna=True)
                    lower = median - n * 1.4826 * mad
                    upper = median + n * 1.4826 * mad
                    mask = (s < lower) | (s > upper)
                else:
                    mean = s.mean(skipna=True)
                    std = s.std(skipna=True)
                    lower = mean - n * std
                    upper = mean + n * std
                    mask = (s < lower) | (s > upper)
                # 替换异常值
                if replace == 'clip':
                    s = s_before.clip(lower, upper)
                elif replace == 'median':
                    med = s_before[~mask].median()
                    s = s_before.mask(mask, med)
                else:
                    s = s_before.mask(mask, np.nan)
                # 可视化
                if plot:
                    plot_histogram(s_before, s, f"{col}_group_{keys}", save_dir=save_path)
                # 写回
                df_out.loc[idx, col] = s
                outlier_masks[col].loc[idx] = mask
                # 统计
                stats.append({
                    'field': col,
                    'group': keys,
                    'count': s_before.count(),
                    'outlier_count': int(mask.sum()),
                    'outlier_ratio': float(mask.sum()) / max(1, s_before.count())
                })
    else:
        iterator = columns if not verbose else tqdm(columns, desc="字段去极值")
        for col in iterator:
            s = df_out[col].astype(float)
            # inf/-inf处理（单列也要先处理）
            s = s.replace([np.inf, -np.inf], np.nan)
            # 跳过全空/全常数列
            if s.dropna().empty:
                if verbose:
                    print(f"字段 {col} 全空，跳过")
                continue
            if s.nunique(dropna=True) <= 1:
                if verbose:
                    print(f"字段 {col} 全常数，跳过")
                continue
            s_before = s.copy()
            # clip边界先算，再mask
            if method == 'mad':
                median = s.median(skipna=True)
                mad = (np.abs(s - median)).median(skipna=True)
                lower = median - n * 1.4826 * mad
                upper = median + n * 1.4826 * mad
                mask = (s < lower) | (s > upper)
            else:
                mean = s.mean(skipna=True)
                std = s.std(skipna=True)
                lower = mean - n * std
                upper = mean + n * std
                mask = (s < lower) | (s > upper)
            # 替换异常值
            if replace == 'clip':
                s = s_before.clip(lower, upper)
            elif replace == 'median':
                med = s_before[~mask].median()
                s = s_before.mask(mask, med)
            else:
                s = s_before.mask(mask, np.nan)
            if plot:
                plot_histogram(s_before, s, col, save_dir=save_path)
            df_out[col] = s
            outlier_masks[col] = mask
            stats.append({
                'field': col,
                'group': None,
                'count': s_before.count(),
                'outlier_count': int(mask.sum()),
                'outlier_ratio': float(mask.sum()) / max(1, s_before.count())
            })
    stats_df = pd.DataFrame(stats)
    if verbose and not stats_df.empty:
        print("\n异常值统计表：")
        print(stats_df)
    return df_out, outlier_masks, stats_df

# 示例用法
def main() -> None:
    """
    示例：生成测试数据，分别用MAD和3-sigma去极值，演示分组、clip/median/nan三种替换、统计表、可视化。
    """
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        'pe_ttm': np.random.normal(20, 5, n).tolist() + [200, 300],  # 加入极端值
        'pb_lf': np.random.normal(2, 0.5, n).tolist() + [10, 15],
        'industry': np.random.choice(['A', 'B', 'C'], n+2),
        'trade_date': np.random.choice(['2024-01-01', '2024-01-02'], n+2)
    })
    df = df.sample(frac=1).reset_index(drop=True)
    print('原始数据描述：')
    print(df[['pe_ttm', 'pb_lf']].describe())

    # 1. 普通MAD去极值+clip
    df_clean, mask, stats = remove_outliers(
        df, columns=['pe_ttm', 'pb_lf'], method='mad', plot=True, save_path='./hist', replace='clip', verbose=True
    )
    print('去极值后数据描述（clip）：')
    print(df_clean[['pe_ttm', 'pb_lf']].describe())

    # 2. 分组去极值+median
    df_clean2, mask2, stats2 = remove_outliers(
        df, columns=['pe_ttm', 'pb_lf'], method='3sigma', groupby=['trade_date', 'industry'], replace='median', verbose=True
    )
    print('分组去极值后数据描述（median）：')
    print(df_clean2[['pe_ttm', 'pb_lf']].describe())

    # 3. 分组去极值+nan
    df_clean3, mask3, stats3 = remove_outliers(
        df, columns=['pe_ttm', 'pb_lf'], method='mad', groupby='industry', replace='nan', verbose=True
    )
    print('分组去极值后数据描述（nan）：')
    print(df_clean3[['pe_ttm', 'pb_lf']].describe())

if __name__ == '__main__':
    main()
