"""
数据清洗与股票池构建（机构级，2010-01-01至2024-12-31，训练/测试集切分）
"""
import pandas as pd
import numpy as np
import os
import logging

from data_process.outlier_removal import remove_outliers

# 配置参数
TOTAL_START = "2010-01-01"
TOTAL_END = "2024-12-31"
TRAIN_END = "2018-12-31"
TEST_START = "2019-01-01"
DATA_DIR = "../data_raw"
CLEAN_DIR = "../data_cleaned"
LOG_DIR = "../logs"
LOG_FILE = os.path.join(LOG_DIR, "cleaning_warnings.log")
OUTLIER_METHOD = "mad"
OUTLIER_N = 3.0
OUTLIER_REPLACE = "clip"
OUTLIER_GROUPBY = "trade_date"
OUTLIER_PLOT = False
OUTLIER_PLOT_DIR = os.path.join(LOG_DIR, "outlier_plots")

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
    df_clean = df_clean[df_clean['trade_date'] - df_clean['ipo_date'] >= pd.Timedelta(days=252)]
    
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
    
    # 剔除停牌（status!=交易）
    if 'status' in df_clean.columns:
        df_clean = df_clean[df_clean['status'] == '交易']

    # 剔除ST、*ST、退市股（名称过滤）
    if 'name' in df_clean.columns:
        df_clean = df_clean[~df_clean['name'].str.contains('ST|退', na=False)]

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
    import logging
    
    # 换手率<0.001或成交量为0的剔除
    market = market[(market['turn'] >= 0.001) & (market['volume'] > 0)]
    
    # 增加日均成交额>1亿的流动性过滤（滚动252天）
    if 'amt' in market.columns:
        # 使用滚动252天均值，避免早期数据不足
        market = market.copy()
        market['rolling_avg_amt'] = market.groupby('code')['amt'].transform(
            lambda x: x.rolling(252, min_periods=20).mean()
        )
        
        # 过滤滚动252天日均成交额>1亿的股票
        valid_liquid_stocks = market['rolling_avg_amt'] > 100000000
        market = market[valid_liquid_stocks]
        
        # 记录过滤结果
        filtered_count = len(market)
        logging.info(f"流动性过滤完成：保留{filtered_count}只股票（日均成交额>1亿）")
        
        # 删除临时列
        market = market.drop('rolling_avg_amt', axis=1, errors='ignore')
    else:
        logging.warning("流动性过滤：amt字段缺失，跳过成交额过滤")
    
    return market


def add_can_trade_flag(market):
    market = market.copy()
    if all(col in market.columns for col in ['close', 'high', 'low', 'volume']):
        # 涨跌停判断
        not_limit = (market['close'] != market['high']) & (market['close'] != market['low'])
        # 成交量判断
        has_volume = market['volume'] > 0
        # 停牌判断（如果有status字段）
        if 'status' in market.columns:
            is_trading = market['status'] == '交易'
            market['can_trade'] = not_limit & has_volume & is_trading
        else:
            market['can_trade'] = not_limit & has_volume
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
    announce_candidates = ['announce_date', 'ann_dt', 'actual_ann_dt']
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

    # 财报 T+2 交易日延迟，防未来函数 - 只移动财务数据列，保留trade_date和code
    aligned = aligned.sort_values(['code', 'trade_date'])
    # 识别需要移动的财务数据列（排除trade_date、code、announce_col）
    fin_cols = [col for col in aligned.columns if col not in ['trade_date', 'code', announce_col]]
    if fin_cols:
        # 按股票分组，只对财务列进行shift
        aligned[fin_cols] = aligned.groupby('code')[fin_cols].shift(2)
    
    aligned = aligned.drop(columns=[announce_col], errors='ignore')
    aligned = aligned.drop_duplicates(subset=['trade_date', 'code'], keep='last')
    return aligned


def convert_inf_to_nan(df):
    """Convert inf/-inf to NaN before outlier processing."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        return df

    df = df.copy()
    inf_count = int(np.isinf(df[numeric_cols].to_numpy()).sum())
    if inf_count > 0:
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        msg = f"inf/-inf 转 NaN 共 {inf_count} 个值。"
        print(f"Info: {msg}")
        logging.info(msg)
    return df


def get_outlier_columns(big_df):
    """Select numeric columns used by outlier removal toolkit."""
    candidates = [
        'open', 'high', 'low', 'close', 'pre_close',
        'volume', 'amt', 'turn', 'mkt_cap_ard', 'cum_adjustfactor',
        'pe_ttm', 'pb_lf', 'ps_ttm', 'val_market_cap'
    ]
    cols = [c for c in candidates if c in big_df.columns]
    for col in cols:
        big_df[col] = pd.to_numeric(big_df[col], errors='coerce')
    return cols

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
                    df.dropna(subset=['trade_date','code',col], inplace=True)
                    after = len(df)
                    if before != after:
                        msg = f"行业表 {col} 缺失剔除 {before - after} 行。"
                        print(f"Warning: {msg}")
                        logging.warning(msg)
            # 输出行业映射表
            industry_map_cols = [col for col in ['code', 'industry_sw', 'industry_sw1', 'industry_sw2', 'industry_sw3'] if col in df.columns]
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
    market = add_can_trade_flag(market)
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
        industry = industry.sort_values(['trade_date','code'])
        industry = industry.groupby(['trade_date','code'], as_index=False).head(1)
        try:
            assert industry.set_index(['trade_date','code']).index.is_unique, "行业表 trade_date+code 不唯一！"
        except AssertionError as e:
            logging.error(str(e))
            raise
    # 合并行情、财务、行业为一张大表
    big_df = market.merge(fin, on=['trade_date', 'code'], how='left')
    big_df = big_df.merge(industry, on=['trade_date', 'code'], how='left')

    # 先做 inf -> NaN，再执行关键字段dropna
    big_df = convert_inf_to_nan(big_df)

    # 二次缺失值填充（轻量ffill，防未来函数）
    # 只对合并后产生的缺失值进行前向填充，减少数据损失
    big_df = big_df.sort_values(['code', 'trade_date'])
    # 按股票分组进行前向填充，只用历史信息
    big_df = big_df.groupby('code').apply(lambda df: df.ffill()).reset_index(drop=True)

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
    outlier_cols = get_outlier_columns(big_df)
    if outlier_cols:
        groupby_key = OUTLIER_GROUPBY if OUTLIER_GROUPBY in big_df.columns else None
        big_df, _, outlier_stats = remove_outliers(
            big_df,
            columns=outlier_cols,
            method=OUTLIER_METHOD,
            n=OUTLIER_N,
            plot=OUTLIER_PLOT,
            plot_dir=OUTLIER_PLOT_DIR,
            inplace=False,
            groupby=groupby_key,
            replace=OUTLIER_REPLACE,
            logger=logging.getLogger(__name__),
            verbose=False,
        )
        if not outlier_stats.empty:
            os.makedirs(CLEAN_DIR, exist_ok=True)
            stats_path = os.path.join(CLEAN_DIR, 'outlier_stats.parquet')
            outlier_stats.to_parquet(stats_path, index=False)
            msg = f"异常值统计已保存：{stats_path}，记录数={len(outlier_stats)}。"
            print(f"Info: {msg}")
            logging.info(msg)

    # ----------- 缺失率统计输出（合并后大表） -----------
    na_rate = big_df.isnull().mean().sort_values(ascending=False)
    na_rate = na_rate[na_rate > 0]
    if not na_rate.empty:
        msg = f"字段缺失率统计（仅显示有缺失的字段）：\n{na_rate}"
        print(f"Info: {msg}")
        logging.info(msg)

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
