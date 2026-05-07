"""
VIF collinearity check for factor features.
"""

from __future__ import annotations

import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor


def calc_vif(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """
    计算因子的方差膨胀因子VIF，检测共线性
    :param df: 因子数据
    :param features: 要检验的因子列表
    :return: VIF结果表
    """
    # 去掉缺失值
    df_vif = df[features].dropna()
    if df_vif.empty:
        return pd.DataFrame({"feature": features, "VIF": [float("nan")] * len(features)})

    vif_data = pd.DataFrame()
    vif_data["feature"] = features
    vif_data["VIF"] = [variance_inflation_factor(df_vif.values, i) for i in range(len(features))]

    print("=" * 50)
    print("【因子共线性VIF检验结果】")
    print(vif_data)
    print("=" * 50)
    print("机构标准：VIF < 5 安全，VIF > 10 严重共线")

    return vif_data
