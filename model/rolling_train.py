"""
Rolling Ridge training and strict out-of-sample slicing.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import Ridge


def rolling_train(df: pd.DataFrame, train_window: int = 252) -> pd.DataFrame:
    """
    3. 滚动训练模型（原样照抄核心逻辑）
    """
    df = df.sort_values("date").copy()
    df = df.dropna(subset=["y"])
    features = ["PE_clean_std", "PB_clean_std", "ROE_clean_std"]
    dates = df["date"].dropna().sort_values().unique()
    pred_list = []

    for _, date in enumerate(dates):
        train = df[df["date"] < date].tail(train_window)
        test = df[df["date"] == date].copy()

        train = train.dropna(subset=features + ["y"])
        test = test.dropna(subset=features)

        if len(train) < 60 or test.empty:
            continue

        X_train = train[features]
        y_train = train["y"]

        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train)

        X_test = test[features]
        test["pred_return"] = model.predict(X_test)
        pred_list.append(test)

    if not pred_list:
        return pd.DataFrame(columns=list(df.columns) + ["pred_return"])
    return pd.concat(pred_list).reset_index(drop=True)


def get_out_of_sample_pred(df_pred: pd.DataFrame, test_ratio: float = 0.3) -> pd.DataFrame:
    """
    【机构纯样本外检验】
    按时间切分：前70% 训练期 | 后30% 纯样本外（测试集）
    样本外期间：只预测、不参与任何训练
    """
    if df_pred.empty:
        return df_pred

    dates = pd.Series(df_pred["date"].dropna().unique()).sort_values().to_numpy()
    split_idx = int(len(dates) * (1 - test_ratio))
    test_dates = dates[split_idx:]

    df_pred_oos = df_pred[df_pred["date"].isin(test_dates)].copy()

    print("=" * 50)
    print("【纯样本外检验】")
    print(f"全部日期数量 : {len(dates)}")
    print(f"样本外日期数 : {len(test_dates)}")
    if len(test_dates) > 0:
        print(f"样本外开始日 : {test_dates[0]}")
        print(f"样本外结束日 : {test_dates[-1]}")
    print("=" * 50)

    return df_pred_oos
