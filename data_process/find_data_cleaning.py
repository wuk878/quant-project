"""
iFinD数据清洗与股票池构建（机构级，2010-01-01至2024-12-31，训练/测试集切分）
说明：
1. 该脚本保持与 data_cleaning.py 相同清洗逻辑。
2. 依赖 data_read/find_data_download.py 产出的同名标准化字段与文件。
"""

import pandas as pd
import numpy as np
import os
import logging

# 配置参数
TOTAL_START = "2010-01-01"
TOTAL_END = "2024-12-31"
TRAIN_END = "2018-12-31"
TEST_START = "2019-01-01"
DATA_DIR = "../data_raw"
CLEAN_DIR = "../data_cleaned"
LOG_DIR = "../logs"
LOG_FILE = os.path.join(LOG_DIR, "cleaning_warnings.log")

# 日志配置
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=LOG_FILE,
    filemode='a',
    format='%(asctime)s %(levelname)s: %(message)s',
    level=logging.INFO
)


# 1. 读取原始数据
def load_raw_data():
    market = pd.read_parquet(os.path.join(DATA_DIR, "market_data.parquet"))
    ipo_delist = pd.read_parquet(os.path.join(DATA_DIR, "ipo_delist.parquet"))
    st = pd.read_parquet(os.path.join(DATA_DIR, "st_status.parquet"))
    fin = pd.read_parquet(os.path.join(DATA_DIR, "financial_ttm.parquet"))
    industry = pd.read_parquet(os.path.join(DATA_DIR, "industry_data.parquet"))
    return market, ipo_delist, st, fin, industry


# 2. 股票池风控过滤
def filter_stocks(df_raw_market, df_raw_ipo, df_raw_st):
    # 使用显式副本防止隐式修改原始数据
    df_clean = df_raw_market.copy()
    df_ipo = df_raw_ipo.copy()

    df_clean['trade_date'] = df_clean.index
    df_ipo['ipo_date'] = pd.to_datetime(df_ipo['ipo_date'])
    df_clean = df_clean.merge(df_ipo[['ipo_date']], left_on='code', right_index=True, how='left')
    df_clean = df_clean[df_clean['trade_date'] - df_clean['ipo_date'] >= pd.Timedelta(days=365)]

    # 剔除退市股
    if 'delist_date' in df_ipo.columns:
        df_ipo['delist_date'] = pd.to_datetime(df_ipo['delist_date'])
        df_clean = df_clean.merge(df_ipo[['delist_date']], left_on='code', right_index=True, how='left')
        df_clean = df_clean[(df_clean['delist_date'].isna()) | (df_clean['trade_date'] <= df_clean['delist_date'])]

    # 剔除ST股
    df_st = df_raw_st.stack().reset_index()
    df_st.columns = ['trade_date', 'code', 'is_st']
    df_st['trade_date'] = pd.to_datetime(df_st['trade_date'])
    df_clean = df_clean.merge(df_st, on=['trade_date', 'code'], how='left')
    df_clean = df_clean[df_clean['is_st'] != 1]

    return df_clean


# 3. 行情数据缺失值处理（机构级：只用前向填充，连续缺失剔除，截面缺失剔除）
def fill_market_na(market, max_consec_na=30, max_cross_na=0.3):
    # 1. 按股票分组前向填充（只用ffill，绝不bfill/插值，防未来函数）
    market = market.sort_values(['code', 'trade_date'])
    market = market.groupby('code').apply(lambda df: df.ffill()).reset_index(drop=True)

    # 2. 剔除连续缺失超阈值的股票（如停牌、退市）
    key_cols = ['close', 'open', 'high', 'low', 'volume', 'amt']
    if all(col in market.columns for col in key_cols):
        def max_consec_na_count(x):
            # 统计每只股票关键字段最大连续缺失天数
            is_na = x[key_cols].isna().any(axis=1).astype(int)
            return (is_na.groupby((is_na != is_na.shift()).cumsum()).cumsum() * is_na).max()
        max_na = market.groupby('code').apply(max_consec_na_count)
        drop_codes = max_na[max_na > max_consec_na].index.tolist()
        if drop_codes:
            market = market[~market['code'].isin(drop_codes)]

    # 3. 剔除截面缺失超阈值的日期
    if all(col in market.columns for col in key_cols):
        cross_na = market.groupby('trade_date')[key_cols].apply(lambda x: x.isna().any(axis=1).mean())
        drop_dates = cross_na[cross_na > max_cross_na].index.tolist()
        if drop_dates:
            market = market[~market['trade_date'].isin(drop_dates)]

    return market


# 4. 剔除流动性极差股票
def filter_liquidity(market):
    # 换手率<0.001或成交量为0的剔除
    market = market[(market['turn'] >= 0.001) & (market['volume'] > 0)]
    return market


# 5. 财务数据缺失处理（只剔除主键缺失，财务字段允许缺失）
def filter_financial_na(market, fin):
    # 只剔除主键缺失，财务字段允许缺失
    fin = fin.dropna(subset=['trade_date', 'code'])
    market = market[market['code'].isin(fin['code'])]
    return market, fin


def align_financial_by_announce_date(market, fin):
    """
    若财务表含披露日字段，则仅使用 trade_date 当天可见的最近已披露财务数据，防止未来函数。
    若无披露日字段，则保持原逻辑不变。
    """
    announce_candidates = [
        'announce_date', 'ann_dt', 'actual_ann_dt',
        'publish_date', 'ths_publish_date_stock'
    ]
    announce_col = next((c for c in announce_candidates if c in fin.columns), None)
    if announce_col is None:
        print("Info: 财务表无披露日字段，沿用原trade_date合并逻辑。")
        return fin

    fin_aligned = fin.copy()
    fin_aligned['code'] = fin_aligned['code'].astype(str)
    fin_aligned[announce_col] = pd.to_datetime(fin_aligned[announce_col], errors='coerce')
    fin_aligned = fin_aligned.dropna(subset=['code', announce_col])

    if 'trade_date' in fin_aligned.columns:
        fin_aligned = fin_aligned.rename(columns={'trade_date': 'report_date'})

    market_keys = market[['trade_date', 'code']].copy()
    market_keys['trade_date'] = pd.to_datetime(market_keys['trade_date'])
    market_keys['code'] = market_keys['code'].astype(str)
    market_keys = market_keys.drop_duplicates().sort_values(['code', 'trade_date'])

    fin_aligned = fin_aligned.sort_values(['code', announce_col])
    aligned = pd.merge_asof(
        market_keys,
        fin_aligned,
        left_on='trade_date',
        right_on=announce_col,
        by='code',
        direction='backward'
    )

    aligned = aligned.drop(columns=[announce_col], errors='ignore')
    aligned = aligned.drop_duplicates(subset=['trade_date', 'code'], keep='last')
    return aligned


def filter_extreme_values(big_df):
    """保守异常值过滤，避免极端脏数据影响回测。"""
    if big_df.empty:
        return big_df

    mask = pd.Series(True, index=big_df.index)

    # 市值下限：1亿
    if 'mkt_cap_ard' in big_df.columns:
        mask &= big_df['mkt_cap_ard'].isna() | (big_df['mkt_cap_ard'] >= 1e8)

    # 换手率合理区间
    if 'turn' in big_df.columns:
        mask &= big_df['turn'].isna() | ((big_df['turn'] >= 0) & (big_df['turn'] <= 1))

    # 常见估值字段应为正
    for col in ['pe_ttm', 'pb_lf', 'ps_ttm']:
        if col in big_df.columns:
            mask &= big_df[col].isna() | (big_df[col] > 0)

    # 资产负债率通常在[0, 100]
    if 'debttoassets' in big_df.columns:
        mask &= big_df['debttoassets'].isna() | ((big_df['debttoassets'] >= 0) & (big_df['debttoassets'] <= 100))

    before = len(big_df)
    filtered = big_df[mask].copy()
    after = len(filtered)
    if before != after:
        dropped = big_df[~mask]
        msg = f"异常值过滤剔除 {before - after} 行，示例：\n{dropped.head(3).to_dict(orient='records')}"
        print(f"Info: {msg}")
        logging.warning(msg)
    return filtered


# 6. 划分训练集和测试集
def split_and_save(big_df):
    big_df['trade_date'] = pd.to_datetime(big_df['trade_date'])
    train_data = big_df[big_df['trade_date'] <= TRAIN_END]
    test_data = big_df[big_df['trade_date'] >= TEST_START]
    os.makedirs(CLEAN_DIR, exist_ok=True)
    train_data.to_parquet(os.path.join(CLEAN_DIR, 'train_data.parquet'))
    test_data.to_parquet(os.path.join(CLEAN_DIR, 'test_data.parquet'))


# 主流程
def main():
    market, ipo_delist, st, fin, industry = load_raw_data()

    # ----------- 合并前所有表类型标准化和唯一性assert -----------
    for df, name in zip([market, fin, industry], ['market', 'fin', 'industry']):
        if 'trade_date' in df.columns:
            df['trade_date'] = pd.to_datetime(df['trade_date'])
        if 'code' in df.columns:
            df['code'] = df['code'].astype(str)

        # 缺失值防御
        if name == 'industry':
            # 兼容多级行业，industry_sw1/2/3
            for col in ['industry_sw', 'industry_sw1', 'industry_sw2', 'industry_sw3']:
                if col in df.columns:
                    before = len(df)
                    df.dropna(subset=['trade_date', 'code', col], inplace=True)
                    after = len(df)
                    if before != after:
                        msg = f"行业表 {col} 缺失剔除 {before - after} 行。"
                        print(f"Warning: {msg}")
                        logging.warning(msg)

            # 输出行业映射表
            industry_map_cols = [
                col for col in ['code', 'industry_sw', 'industry_sw1', 'industry_sw2', 'industry_sw3']
                if col in df.columns
            ]
            if industry_map_cols:
                os.makedirs(CLEAN_DIR, exist_ok=True)
                df_map = df[industry_map_cols].drop_duplicates()
                df_map.to_parquet(os.path.join(CLEAN_DIR, 'industry_mapping.parquet'))

        if name == 'fin':
            # 只剔除主键缺失，财务字段允许缺失
            before = len(df)
            df.dropna(subset=['trade_date', 'code'], inplace=True)
            after = len(df)
            if before != after:
                msg = f"财务表主键缺失剔除 {before - after} 行。"
                print(f"Warning: {msg}")
                logging.warning(msg)

        # 唯一性检查：market要求唯一，fin/industry允许先去重后再校验
        if set(['trade_date', 'code']).issubset(df.columns):
            is_unique = df.set_index(['trade_date', 'code']).index.is_unique
            if name == 'market':
                try:
                    assert is_unique, "market表 trade_date+code 不唯一！"
                except AssertionError as e:
                    logging.error(str(e))
                    raise
            elif not is_unique:
                msg = f"{name}表 trade_date+code 不唯一，后续步骤将进行去重处理。"
                print(f"Info: {msg}")
                logging.info(msg)

    market = filter_stocks(market, ipo_delist, st)
    market = fill_market_na(market, max_consec_na=30, max_cross_na=0.3)
    market = filter_liquidity(market)
    market, fin = filter_financial_na(market, fin)
    fin = align_financial_by_announce_date(market, fin)

    # ----------- 财务数据去重，确保每个trade_date+code唯一 -----------
    if not fin.empty:
        group_cols = ['trade_date', 'code']
        if 'report_period' in fin.columns:
            fin = fin.sort_values(group_cols + ['report_period'], ascending=[True, True, False])
        else:
            fin = fin.sort_values(group_cols)
        fin = fin.groupby(group_cols, as_index=False).head(1)
        try:
            assert fin.set_index(['trade_date', 'code']).index.is_unique, "财务数据去重后 trade_date+code 仍不唯一！"
        except AssertionError as e:
            logging.error(str(e))
            raise

    # ----------- 行业表唯一性assert和去重 -----------
    if not industry.empty:
        industry = industry.sort_values(['trade_date', 'code'])
        industry = industry.groupby(['trade_date', 'code'], as_index=False).head(1)
        try:
            assert industry.set_index(['trade_date', 'code']).index.is_unique, "行业表 trade_date+code 不唯一！"
        except AssertionError as e:
            logging.error(str(e))
            raise

    # 合并行情、财务、行业为一张大表
    big_df = market.merge(fin, on=['trade_date', 'code'], how='left')
    big_df = big_df.merge(industry, on=['trade_date', 'code'], how='left')

    big_df = filter_extreme_values(big_df)

    # ----------- 缺失率统计输出（合并后大表） -----------
    na_rate = big_df.isnull().mean().sort_values(ascending=False)
    na_rate = na_rate[na_rate > 0]
    if not na_rate.empty:
        msg = f"字段缺失率统计（仅显示有缺失的字段）：\n{na_rate}"
        print(f"Info: {msg}")
        logging.info(msg)

    # 合并后剔除所有关键字段缺失的行，保证全流程无缺失
    # 关键字段：行情主字段、行业分类（多级），必须100%无缺失，财务字段允许缺失
    key_cols = [
        'close', 'open', 'high', 'low', 'volume', 'amt', 'cum_adjustfactor',
        'industry_sw', 'industry_sw1', 'industry_sw2', 'industry_sw3'
    ]
    key_cols = [col for col in key_cols if col in big_df.columns]
    before_dropna = len(big_df)
    big_df = big_df.dropna(subset=key_cols)
    after_dropna = len(big_df)
    if before_dropna != after_dropna:
        msg = f"关键字段缺失剔除 {before_dropna - after_dropna} 行。"
        print(f"Warning: {msg}")
        logging.warning(msg)
    # 财务字段允许缺失，后续因子工程/建模阶段灵活处理

    # ----------- 工程化优化部分 -----------
    # 1. 唯一性检查
    try:
        assert big_df.set_index(['trade_date', 'code']).index.is_unique, "trade_date+code 存在重复，需检查合并逻辑！"
    except AssertionError as e:
        logging.error(str(e))
        raise

    # 2. 字段冗余清理（如有 _x/_y 后缀的重复字段）
    drop_cols = [col for col in big_df.columns if col.endswith('_x') or col.endswith('_y')]
    big_df.drop(columns=drop_cols, inplace=True, errors='ignore')

    # 3. 类型标准化
    big_df['code'] = big_df['code'].astype(str)
    big_df['trade_date'] = pd.to_datetime(big_df['trade_date'])

    # 4. 排序
    big_df = big_df.sort_values(['trade_date', 'code']).reset_index(drop=True)

    # 5. 缺失值日志（细化输出缺失字段和数量）
    null_summary = big_df.isnull().sum()
    null_summary = null_summary[null_summary > 0]
    if not null_summary.empty:
        msg = f"合并后仍有缺失值，请检查数据完整性！\n{null_summary}"
        print(f"Warning: {msg}")
        logging.warning(msg)

    # ----------- 内存优化：价格字段转 float32 -----------
    price_cols = [
        'close', 'open', 'high', 'low', 'amt', 'val_market_cap'
    ]
    for col in price_cols:
        if col in big_df.columns and big_df[col].dtype == 'float64':
            big_df[col] = big_df[col].astype('float32')

    split_and_save(big_df)


if __name__ == "__main__":
    main()
