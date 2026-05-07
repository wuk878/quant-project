"""
Baostock数据下载主流程（2010-01-01至2024-12-31，训练/测试集切分）
说明：
1. 整体流程、输出文件名、断点续跑逻辑与 wind_data_download.py 保持一致。
2. 仅替换为 Baostock 接口与字段映射，便于直接接入既有清洗流程。
"""

import os
import time

import baostock as bs
import pandas as pd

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
    print(f"[BaostockDownload] {msg}")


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


def call_baostock_with_retry(func, *args, **kwargs):
    last_err = None
    for i in range(1, MAX_RETRY + 1):
        try:
            res = func(*args, **kwargs)
            if getattr(res, "error_code", "-1") == "0":
                return res
            last_err = f"error_code={getattr(res, 'error_code', 'unknown')}, error_msg={getattr(res, 'error_msg', '')}"
        except Exception as e:
            last_err = str(e)
        log(f"调用失败，第{i}/{MAX_RETRY}次重试，错误: {last_err}")
        time.sleep(RETRY_SLEEP)
    raise RuntimeError(f"Baostock接口调用失败: {last_err}")


def resultset_to_df(rs):
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    fields = list(getattr(rs, "fields", []))
    if rows:
        return pd.DataFrame(rows, columns=fields)
    return pd.DataFrame(columns=fields)


def wind_to_bs_code(code):
    c = str(code).strip()
    if not c:
        return c
    if c.lower().startswith(("sh.", "sz.", "bj.")):
        return c.lower()
    if "." in c:
        sec, ex = c.split(".", 1)
        ex_low = ex.lower()
        if ex_low in {"sh", "sz", "bj"}:
            return f"{ex_low}.{sec}"
    return c.lower()


def bs_to_wind_code(code):
    c = str(code).strip().lower()
    if "." not in c:
        return c.upper()
    ex, sec = c.split(".", 1)
    if ex in {"sh", "sz", "bj"}:
        return f"{sec}.{ex.upper()}"
    return c.upper()


def is_a_share_bs_code(code):
    c = str(code).strip().lower()
    return c.startswith((
        "sh.600",
        "sh.601",
        "sh.603",
        "sh.605",
        "sh.688",
        "sz.000",
        "sz.001",
        "sz.002",
        "sz.003",
        "sz.300",
        "bj.",
    ))


def start_baostock():
    login_res = bs.login()
    if getattr(login_res, "error_code", "-1") != "0":
        raise RuntimeError(f"Baostock登录失败: {getattr(login_res, 'error_msg', '')}")
    log("Baostock登录成功")


def stop_baostock():
    try:
        bs.logout()
    except Exception:
        pass


def get_trade_days():
    rs = call_baostock_with_retry(bs.query_trade_dates, TOTAL_START, TOTAL_END)
    df = resultset_to_df(rs)
    if df.empty:
        return []

    date_col = "calendar_date" if "calendar_date" in df.columns else "date"
    trade_col = "is_trading_day" if "is_trading_day" in df.columns else None
    if trade_col is not None:
        df = df[df[trade_col].astype(str) == "1"]
    return df[date_col].astype(str).tolist()


def get_all_a_stocks(date):
    rs = call_baostock_with_retry(bs.query_all_stock, date)
    df = resultset_to_df(rs)
    if df.empty or "code" not in df.columns:
        return []

    codes = []
    for bs_code in df["code"].dropna().astype(str).tolist():
        if is_a_share_bs_code(bs_code):
            codes.append(bs_to_wind_code(bs_code))
    return sorted(list(set(codes)))


def download_market_data(stock_list, start, end, save_path=None):
    fields = ["open", "high", "low", "close", "pre_close", "volume", "amt", "turn", "mkt_cap_ard", "cum_adjustfactor"]
    all_parts = []
    total = len(stock_list)

    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载行情数据: 第{bidx}批，股票数={len(batch)}")
        batch_parts = []

        for idx, code in enumerate(batch, start=1):
            bs_code = wind_to_bs_code(code)
            try:
                rs = call_baostock_with_retry(
                    bs.query_history_k_data_plus,
                    bs_code,
                    "date,open,high,low,close,preclose,volume,amount,turn",
                    start,
                    end,
                    "d",
                    "2",
                )
                df = resultset_to_df(rs)
            except Exception as e:
                log(f"[警告] 行情下载失败，code={code}，错误: {e}")
                continue

            if df.empty or "date" not in df.columns:
                continue

            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df[df["date"].notna()].copy()
            if df.empty:
                continue

            df = df.set_index("date").sort_index()
            df = df.rename(columns={"preclose": "pre_close", "amount": "amt"})

            for c in ["open", "high", "low", "close", "pre_close", "volume", "amt", "turn"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")

            try:
                af_rs = call_baostock_with_retry(bs.query_adjust_factor, bs_code, start, end)
                af_df = resultset_to_df(af_rs)
                if not af_df.empty and "date" in af_df.columns:
                    af_df["date"] = pd.to_datetime(af_df["date"], errors="coerce")
                    af_df = af_df[af_df["date"].notna()].copy()
                    if not af_df.empty:
                        af_df = af_df.set_index("date").sort_index()
                        af_col = None
                        for candidate in ["adjustfactor", "adjustFactor", "factor", "adj_factor"]:
                            if candidate in af_df.columns:
                                af_col = candidate
                                break
                        if af_col is not None:
                            df["cum_adjustfactor"] = pd.to_numeric(af_df[af_col], errors="coerce")
            except Exception as e:
                log(f"[警告] 复权因子下载失败，code={code}，错误: {e}")

            if "cum_adjustfactor" not in df.columns:
                df["cum_adjustfactor"] = pd.NA

            # Baostock日线接口无总市值日频字段，先置空保持字段兼容。
            df["mkt_cap_ard"] = pd.NA
            df["code"] = code

            for c in fields:
                if c not in df.columns:
                    df[c] = pd.NA

            batch_parts.append(df[fields + ["code"]])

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


def query_industry_snapshot(end_date):
    try:
        rs = call_baostock_with_retry(bs.query_stock_industry, end_date)
    except Exception:
        rs = call_baostock_with_retry(bs.query_stock_industry)
    df = resultset_to_df(rs)
    if df.empty or "code" not in df.columns:
        return {}

    industry_col = "industry" if "industry" in df.columns else None
    date_col = "updateDate" if "updateDate" in df.columns else ("date" if "date" in df.columns else None)
    out = {}
    for _, row in df.iterrows():
        bs_code = str(row.get("code", "")).strip()
        if not bs_code:
            continue
        out[bs_code] = {
            "industry_sw": row.get(industry_col) if industry_col is not None else None,
            "date": row.get(date_col) if date_col is not None else end_date,
        }
    return out


def download_industry_data(stock_list, start, end, save_path=None):
    all_parts = []
    total = len(stock_list)
    industry_map = query_industry_snapshot(end)

    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载行业数据: 第{bidx}批，股票数={len(batch)}")
        batch_parts = []

        for idx, code in enumerate(batch, start=1):
            bs_code = wind_to_bs_code(code)
            row = industry_map.get(bs_code, {})
            industry_name = row.get("industry_sw")
            row_date = pd.to_datetime(row.get("date", start), errors="coerce")
            if pd.isna(row_date):
                row_date = pd.to_datetime(start)

            df = pd.DataFrame({"industry_sw": [industry_name], "code": [code]}, index=[row_date])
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


def query_stock_basic_map():
    rs = call_baostock_with_retry(bs.query_stock_basic)
    df = resultset_to_df(rs)
    if df.empty or "code" not in df.columns:
        return {}

    out = {}
    for _, row in df.iterrows():
        wind_code = bs_to_wind_code(row.get("code", ""))
        if not wind_code:
            continue
        ipo_date = row.get("ipoDate") if "ipoDate" in df.columns else None
        out_date = row.get("outDate") if "outDate" in df.columns else None
        if isinstance(out_date, str) and out_date.strip() in {"", "0", "0000-00-00"}:
            out_date = None
        out[wind_code] = {"ipo_date": ipo_date, "delist_date": out_date}
    return out


def download_ipo_delist(stock_list, start, end, save_path=None):
    rows = []
    total = len(stock_list)
    basic_map = query_stock_basic_map()

    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载IPO/退市数据: 第{bidx}批，股票数={len(batch)}")
        batch_rows = []
        for idx, code in enumerate(batch, start=1):
            meta = basic_map.get(code, {})
            batch_rows.append({
                "code": code,
                "ipo_date": meta.get("ipo_date"),
                "delist_date": meta.get("delist_date"),
            })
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
    series_list = []
    total = len(stock_list)
    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载ST状态数据: 第{bidx}批，股票数={len(batch)}")
        batch_series = []
        for idx, code in enumerate(batch, start=1):
            bs_code = wind_to_bs_code(code)
            try:
                rs = call_baostock_with_retry(
                    bs.query_history_k_data_plus,
                    bs_code,
                    "date,isST",
                    start,
                    end,
                    "d",
                    "3",
                )
                df = resultset_to_df(rs)
            except Exception as e:
                log(f"[警告] ST下载失败，code={code}，错误: {e}")
                continue

            if df.empty or "date" not in df.columns or "isST" not in df.columns:
                continue

            idx_dt = pd.to_datetime(df["date"], errors="coerce")
            ser = pd.Series(pd.to_numeric(df["isST"], errors="coerce").fillna(0).values, index=idx_dt, name=code)
            ser = ser[ser.index.notna()]
            if ser.empty:
                continue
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
    fields = "pe_ttm,pb_lf,ps_ttm,yoy_tr,yoyprofit,roe_ttm,debttoassets,ocftoprofit,val_market_cap"
    field_list = fields.split(",")
    all_parts = []
    total = len(stock_list)

    log("[提示] Baostock日频接口无法直接提供 yoy_tr/yoyprofit/roe_ttm/debttoassets/ocftoprofit，相关字段将保留为空。")

    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载财务TTM数据: 第{bidx}批，股票数={len(batch)}")
        batch_parts = []
        for idx, code in enumerate(batch, start=1):
            bs_code = wind_to_bs_code(code)
            try:
                rs = call_baostock_with_retry(
                    bs.query_history_k_data_plus,
                    bs_code,
                    "date,peTTM,pbMRQ,psTTM,turn,amount",
                    start,
                    end,
                    "d",
                    "3",
                )
                df = resultset_to_df(rs)
            except Exception as e:
                log(f"[警告] 财务TTM下载失败，code={code}，错误: {e}")
                continue

            if df.empty or "date" not in df.columns:
                continue

            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df[df["date"].notna()].copy()
            if df.empty:
                continue
            df = df.set_index("date").sort_index()

            if "peTTM" in df.columns:
                df["pe_ttm"] = pd.to_numeric(df["peTTM"], errors="coerce")
            if "pbMRQ" in df.columns:
                df["pb_lf"] = pd.to_numeric(df["pbMRQ"], errors="coerce")
            if "psTTM" in df.columns:
                df["ps_ttm"] = pd.to_numeric(df["psTTM"], errors="coerce")

            turn = pd.to_numeric(df["turn"], errors="coerce") if "turn" in df.columns else pd.Series(index=df.index, dtype=float)
            amount = pd.to_numeric(df["amount"], errors="coerce") if "amount" in df.columns else pd.Series(index=df.index, dtype=float)
            df["val_market_cap"] = pd.NA
            valid = turn > 0
            if valid.any():
                df.loc[valid, "val_market_cap"] = amount[valid] * 100.0 / turn[valid]

            for missing_col in ["yoy_tr", "yoyprofit", "roe_ttm", "debttoassets", "ocftoprofit"]:
                df[missing_col] = pd.NA

            df["code"] = code

            for c in field_list:
                if c not in df.columns:
                    df[c] = pd.NA

            batch_parts.append(df[field_list + ["code"]])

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
    start_baostock()
    try:
        trade_days = get_trade_days()
        log(f"交易日数量: {len(trade_days)}")

        stock_list = get_all_a_stocks(TOTAL_START)
        log(f"股票池数量: {len(stock_list)}")

        market_path = os.path.join(DATA_DIR, "market_data.parquet")
        ipo_path = os.path.join(DATA_DIR, "ipo_delist.parquet")
        st_path = os.path.join(DATA_DIR, "st_status.parquet")
        fin_path = os.path.join(DATA_DIR, "financial_ttm.parquet")
        industry_path = os.path.join(DATA_DIR, "industry_data.parquet")

        market_done = get_downloaded_codes(market_path, code_column="code")
        market_todo = [c for c in stock_list if str(c) not in market_done]
        log(f"行情续跑: 已完成{len(market_done)}只，待下载{len(market_todo)}只")
        market_df = download_market_data(market_todo, TOTAL_START, TOTAL_END, save_path=market_path)
        if market_df.empty:
            market_df = read_parquet_if_exists(market_path)
        log("market_data.parquet 写入完成")

        ipo_done = get_downloaded_codes(ipo_path, code_column="index")
        ipo_todo = [c for c in stock_list if str(c) not in ipo_done]
        log(f"IPO/退市续跑: 已完成{len(ipo_done)}只，待下载{len(ipo_todo)}只")
        ipo_delist_df = download_ipo_delist(ipo_todo, TOTAL_START, TOTAL_END, save_path=ipo_path)
        if ipo_delist_df.empty:
            ipo_delist_df = read_parquet_if_exists(ipo_path)
        log("ipo_delist.parquet 写入完成")

        st_done = get_downloaded_codes(st_path, code_column="columns")
        st_todo = [c for c in stock_list if str(c) not in st_done]
        log(f"ST续跑: 已完成{len(st_done)}只，待下载{len(st_todo)}只")
        st_df = download_st_status(st_todo, TOTAL_START, TOTAL_END, save_path=st_path)
        if st_df.empty:
            st_df = read_parquet_if_exists(st_path)
        log("st_status.parquet 写入完成")

        fin_done = get_downloaded_codes(fin_path, code_column="code")
        fin_todo = [c for c in stock_list if str(c) not in fin_done]
        log(f"财务TTM续跑: 已完成{len(fin_done)}只，待下载{len(fin_todo)}只")
        fin_df = download_financial_ttm(fin_todo, TOTAL_START, TOTAL_END, save_path=fin_path)
        if fin_df.empty:
            fin_df = read_parquet_if_exists(fin_path)
        log("financial_ttm.parquet 写入完成")

        industry_done = get_downloaded_codes(industry_path, code_column="code")
        industry_todo = [c for c in stock_list if str(c) not in industry_done]
        log(f"行业续跑: 已完成{len(industry_done)}只，待下载{len(industry_todo)}只")
        industry_df = download_industry_data(industry_todo, TOTAL_START, TOTAL_END, save_path=industry_path)
        if industry_df.empty:
            industry_df = read_parquet_if_exists(industry_path)
        log("industry_data.parquet 写入完成")

        validate_download_result(market_df, ipo_delist_df, st_df, fin_df, industry_df)
        log("全部下载流程结束")
    finally:
        stop_baostock()


if __name__ == "__main__":
    main()
