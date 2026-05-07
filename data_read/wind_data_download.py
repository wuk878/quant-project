"""
Wind数据下载主流程（2010-01-01至2024-12-31，训练/测试集切分）
"""
from WindPy import w
import pandas as pd
import os
import time

# 配置参数
TOTAL_START = "2010-01-01"
TOTAL_END = "2024-12-31"
TRAIN_END = "2018-12-31"
TEST_START = "2019-01-01"
DATA_DIR = "../data_raw"  # 原始数据保存目录
BATCH_SIZE = 100
MAX_RETRY = 3
RETRY_SLEEP = 2


def log(msg):
    print(f"[WindDownload] {msg}")

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def read_parquet_if_exists(path):
    if os.path.exists(path):
        return pd.read_parquet(path)
    return pd.DataFrame()


def get_downloaded_codes(path, code_column="code"):
    if not os.path.exists(path):
        return set()
    try:
        if code_column == "code":
            code_df = pd.read_parquet(path, columns=["code"])
            return set(code_df["code"].dropna().astype(str).unique().tolist())
        data = pd.read_parquet(path)
        if code_column == "index":
            return set(data.index.astype(str).tolist())
        if code_column == "columns":
            return set([str(c) for c in data.columns])
    except Exception as e:
        log(f"[警告] 读取已下载代码失败: {path}, 错误: {e}")
    return set()


def merge_long_df(existing_df, new_df):
    if existing_df is None or existing_df.empty:
        return new_df.sort_index()
    if new_df is None or new_df.empty:
        return existing_df.sort_index()
    merged = pd.concat([existing_df, new_df], axis=0)
    tmp = merged.reset_index()
    index_col = tmp.columns[0]
    if "code" in tmp.columns:
        tmp = tmp.drop_duplicates(subset=[index_col, "code"], keep="first")
    else:
        tmp = tmp.drop_duplicates(subset=[index_col], keep="first")
    tmp = tmp.sort_values(by=[index_col])
    return tmp.set_index(index_col)


def append_to_parquet(path, new_df, data_type):
    if new_df is None or new_df.empty:
        return read_parquet_if_exists(path)

    if not os.path.exists(path):
        new_df.to_parquet(path)
        return new_df

    existing_df = pd.read_parquet(path)

    if data_type in {"market", "industry", "financial"}:
        merged_df = merge_long_df(existing_df, new_df)
    elif data_type == "ipo_delist":
        merged_df = pd.concat([existing_df, new_df], axis=0)
        merged_df = merged_df[~merged_df.index.duplicated(keep="first")].sort_index()
    elif data_type == "st_status":
        merged_df = existing_df.combine_first(new_df)
        merged_df = merged_df.combine_first(new_df).sort_index()
    else:
        merged_df = pd.concat([existing_df, new_df], axis=0).sort_index()

    merged_df.to_parquet(path)
    return merged_df


def chunked(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]

def call_wind_with_retry(func, *args):
    last_err = None
    for i in range(1, MAX_RETRY + 1):
        try:
            res = func(*args)
            if getattr(res, "ErrorCode", 0) == 0:
                return res
            last_err = f"ErrorCode={res.ErrorCode}"
        except Exception as e:
            last_err = str(e)
        log(f"调用失败，第{i}/{MAX_RETRY}次重试，错误: {last_err}")
        time.sleep(RETRY_SLEEP)
    raise RuntimeError(f"Wind接口调用失败: {last_err}")

def get_trade_days():
    w.start()
    days = call_wind_with_retry(w.tdays, TOTAL_START, TOTAL_END, "")
    return [d.strftime("%Y-%m-%d") for d in days.Data[0]]

def get_all_a_stocks(date):
    w.start()
    res = call_wind_with_retry(w.wset, "sectorconstituent", f"date={date};sectorid=a001010100000000")
    return res.Data[1] if res.ErrorCode == 0 else []

def download_market_data(stock_list, start, end, save_path=None):
    w.start()
    fields = ["open", "high", "low", "close", "pre_close", "volume", "amt", "turn", "mkt_cap_ard", "cum_adjustfactor"]
    fields_str = ",".join(fields)
    all_parts = []
    total = len(stock_list)

    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载行情数据: 第{bidx}批，股票数={len(batch)}")
        batch_parts = []
        for idx, code in enumerate(batch, start=1):
            data = call_wind_with_retry(w.wsd, code, fields_str, start, end, "PriceAdj=F;Days=Alldays")
            if not data.Times:
                continue
            df = pd.DataFrame({f: data.Data[i] for i, f in enumerate(fields)}, index=pd.to_datetime(data.Times))
            df["code"] = code
            batch_parts.append(df)
            if idx % 20 == 0:
                log(f"行情进度: 当前批次{idx}/{len(batch)}，总进度约{min((bidx - 1) * BATCH_SIZE + idx, total)}/{total}")

        if batch_parts:
            batch_df = pd.concat(batch_parts, axis=0).sort_index()
            if save_path:
                append_to_parquet(save_path, batch_df, "market")
            else:
                all_parts.append(batch_df)

    if save_path:
        return read_parquet_if_exists(save_path)

    if not all_parts:
        return pd.DataFrame(columns=fields + ["code"]) 
    market_df = pd.concat(all_parts, axis=0).sort_index()
    return market_df


def download_industry_data(stock_list, start, end, save_path=None):
    w.start()
    all_parts = []
    total = len(stock_list)
    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载行业数据: 第{bidx}批，股票数={len(batch)}")
        batch_parts = []
        for idx, code in enumerate(batch, start=1):
            data = call_wind_with_retry(w.wsd, code, "industry_sw", start, end, "industryType=1;Days=Alldays")
            if not data.Times:
                continue
            df = pd.DataFrame({"industry_sw": data.Data[0]}, index=pd.to_datetime(data.Times))
            df["code"] = code
            batch_parts.append(df)
            if idx % 20 == 0:
                log(f"行业进度: 当前批次{idx}/{len(batch)}，总进度约{min((bidx - 1) * BATCH_SIZE + idx, total)}/{total}")

        if batch_parts:
            batch_df = pd.concat(batch_parts, axis=0).sort_index()
            if save_path:
                append_to_parquet(save_path, batch_df, "industry")
            else:
                all_parts.append(batch_df)

    if save_path:
        return read_parquet_if_exists(save_path)

    if not all_parts:
        return pd.DataFrame(columns=["industry_sw", "code"])
    return pd.concat(all_parts, axis=0).sort_index()

def download_ipo_delist(stock_list, start, end, save_path=None):
    w.start()
    rows = []
    total = len(stock_list)
    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载IPO/退市数据: 第{bidx}批，股票数={len(batch)}")
        batch_rows = []
        for idx, code in enumerate(batch, start=1):
            data = call_wind_with_retry(w.wsd, code, "ipo_date,delist_date", start, end, "")
            ipo_val = data.Data[0][0] if data.Data and len(data.Data[0]) > 0 else None
            delist_val = data.Data[1][0] if len(data.Data) > 1 and len(data.Data[1]) > 0 else None
            batch_rows.append({"code": code, "ipo_date": ipo_val, "delist_date": delist_val})
            if idx % 20 == 0:
                log(f"IPO/退市进度: 当前批次{idx}/{len(batch)}，总进度约{min((bidx - 1) * BATCH_SIZE + idx, total)}/{total}")
        if batch_rows:
            batch_df = pd.DataFrame(batch_rows).set_index("code")
            if save_path:
                append_to_parquet(save_path, batch_df, "ipo_delist")
            else:
                rows.extend(batch_rows)

    if save_path:
        return read_parquet_if_exists(save_path)

    df = pd.DataFrame(rows).set_index("code")
    return df

def download_st_status(stock_list, start, end, save_path=None):
    w.start()
    series_list = []
    total = len(stock_list)
    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载ST状态数据: 第{bidx}批，股票数={len(batch)}")
        batch_series = []
        for idx, code in enumerate(batch, start=1):
            data = call_wind_with_retry(w.wsd, code, "risk_st", start, end, "")
            if not data.Times:
                continue
            ser = pd.Series(data.Data[0], index=pd.to_datetime(data.Times), name=code)
            batch_series.append(ser)
            if idx % 20 == 0:
                log(f"ST进度: 当前批次{idx}/{len(batch)}，总进度约{min((bidx - 1) * BATCH_SIZE + idx, total)}/{total}")

        if batch_series:
            batch_df = pd.concat(batch_series, axis=1).sort_index()
            if save_path:
                append_to_parquet(save_path, batch_df, "st_status")
            else:
                series_list.extend(batch_series)

    if save_path:
        return read_parquet_if_exists(save_path)

    if not series_list:
        return pd.DataFrame()
    return pd.concat(series_list, axis=1).sort_index()

def download_financial_ttm(stock_list, start, end, save_path=None):
    w.start()
    fields = "pe_ttm,pb_lf,ps_ttm,yoy_tr,yoyprofit,roe_ttm,debttoassets,ocftoprofit,val_market_cap"
    field_list = fields.split(",")
    all_parts = []
    total = len(stock_list)
    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载财务TTM数据: 第{bidx}批，股票数={len(batch)}")
        batch_parts = []
        for idx, code in enumerate(batch, start=1):
            data = call_wind_with_retry(w.wsd, code, fields, start, end, "Period=Q;Days=Alldays")
            if not data.Times:
                continue
            df = pd.DataFrame({f: data.Data[i] for i, f in enumerate(field_list)}, index=pd.to_datetime(data.Times))
            df["code"] = code
            batch_parts.append(df)
            if idx % 20 == 0:
                log(f"财务进度: 当前批次{idx}/{len(batch)}，总进度约{min((bidx - 1) * BATCH_SIZE + idx, total)}/{total}")

        if batch_parts:
            batch_df = pd.concat(batch_parts, axis=0).sort_index()
            if save_path:
                append_to_parquet(save_path, batch_df, "financial")
            else:
                all_parts.append(batch_df)

    if save_path:
        return read_parquet_if_exists(save_path)

    if not all_parts:
        return pd.DataFrame(columns=field_list + ["code"])
    fin_df = pd.concat(all_parts, axis=0).sort_index()
    return fin_df


def validate_download_result(market_df, ipo_delist_df, st_df, fin_df, industry_df):
    log("开始数据完整性校验")
    checks = [
        ("market_data", market_df),
        ("ipo_delist", ipo_delist_df),
        ("st_status", st_df),
        ("financial_ttm", fin_df),
        ("industry_data", industry_df),
    ]
    for name, df in checks:
        if df is None or df.empty:
            log(f"[警告] {name} 为空，请检查下载过程")
        else:
            log(f"{name} 行数={len(df)} 列数={len(df.columns)}")

    market_key_cols = ["open", "high", "low", "close", "volume", "amt", "cum_adjustfactor", "code"]
    missing_cols = [c for c in market_key_cols if c not in market_df.columns]
    if missing_cols:
        log(f"[警告] market_data 缺少关键字段: {missing_cols}")

    if not market_df.empty:
        miss_rate = market_df[market_key_cols].isna().mean().to_dict() if all(c in market_df.columns for c in market_key_cols) else {}
        if miss_rate:
            log(f"market_data 关键字段缺失率: {miss_rate}")

def main():
    ensure_dir(DATA_DIR)
    w.start()
    trade_days = get_trade_days()
    log(f"交易日数量: {len(trade_days)}")
    # 以首日为例获取全A股票池
    stock_list = get_all_a_stocks(TOTAL_START)
    log(f"股票池数量: {len(stock_list)}")

    market_path = os.path.join(DATA_DIR, "market_data.parquet")
    ipo_path = os.path.join(DATA_DIR, "ipo_delist.parquet")
    st_path = os.path.join(DATA_DIR, "st_status.parquet")
    fin_path = os.path.join(DATA_DIR, "financial_ttm.parquet")
    industry_path = os.path.join(DATA_DIR, "industry_data.parquet")

    # 下载行情数据
    market_done = get_downloaded_codes(market_path, code_column="code")
    market_todo = [c for c in stock_list if str(c) not in market_done]
    log(f"行情续跑: 已完成{len(market_done)}只，待下载{len(market_todo)}只")
    market_df = download_market_data(market_todo, TOTAL_START, TOTAL_END, save_path=market_path)
    if market_df.empty:
        market_df = read_parquet_if_exists(market_path)
    log("market_data.parquet 写入完成")

    # 下载上市/退市日期
    ipo_done = get_downloaded_codes(ipo_path, code_column="index")
    ipo_todo = [c for c in stock_list if str(c) not in ipo_done]
    log(f"IPO/退市续跑: 已完成{len(ipo_done)}只，待下载{len(ipo_todo)}只")
    ipo_delist_df = download_ipo_delist(ipo_todo, TOTAL_START, TOTAL_END, save_path=ipo_path)
    if ipo_delist_df.empty:
        ipo_delist_df = read_parquet_if_exists(ipo_path)
    log("ipo_delist.parquet 写入完成")

    # 下载ST状态
    st_done = get_downloaded_codes(st_path, code_column="columns")
    st_todo = [c for c in stock_list if str(c) not in st_done]
    log(f"ST续跑: 已完成{len(st_done)}只，待下载{len(st_todo)}只")
    st_df = download_st_status(st_todo, TOTAL_START, TOTAL_END, save_path=st_path)
    if st_df.empty:
        st_df = read_parquet_if_exists(st_path)
    log("st_status.parquet 写入完成")

    # 下载财务TTM数据
    fin_done = get_downloaded_codes(fin_path, code_column="code")
    fin_todo = [c for c in stock_list if str(c) not in fin_done]
    log(f"财务TTM续跑: 已完成{len(fin_done)}只，待下载{len(fin_todo)}只")
    fin_df = download_financial_ttm(fin_todo, TOTAL_START, TOTAL_END, save_path=fin_path)
    if fin_df.empty:
        fin_df = read_parquet_if_exists(fin_path)
    log("financial_ttm.parquet 写入完成")

    # 下载行业数据
    industry_done = get_downloaded_codes(industry_path, code_column="code")
    industry_todo = [c for c in stock_list if str(c) not in industry_done]
    log(f"行业续跑: 已完成{len(industry_done)}只，待下载{len(industry_todo)}只")
    industry_df = download_industry_data(industry_todo, TOTAL_START, TOTAL_END, save_path=industry_path)
    if industry_df.empty:
        industry_df = read_parquet_if_exists(industry_path)
    log("industry_data.parquet 写入完成")

    validate_download_result(market_df, ipo_delist_df, st_df, fin_df, industry_df)
    log("全部下载流程结束")

if __name__ == "__main__":
    main()
