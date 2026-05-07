"""
iFinD数据下载主流程（2010-01-01至2024-12-31，训练/测试集切分）
说明：
1. 本脚本保持与 wind_data_download.py 同样的数据输出结构和文件名。
2. 字段统一标准化为项目既有字段，便于直接复用 data_cleaning 逻辑。
3. 本版仅使用 iFinD MCP HTTP 接口，不依赖 iFinDPy 本地SDK。
"""


import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import requests

# 配置参数
TOTAL_START = "2010-01-01"
TOTAL_END = "2024-12-31"
TRAIN_END = "2018-12-31"
TEST_START = "2019-01-01"
DATA_DIR = "../data_raw"
BATCH_SIZE = 100
MAX_RETRY = 3
RETRY_SLEEP = 2

# 全A股票池默认使用中证全指成分（与Wind方案中“全A池”语义接近）
A_SHARE_INDEX_CODE = "000985.SH"

MCP_URL = "https://api-mcp.51ifind.com:8643/ds-mcp-servers/hexin-ifind-ds-stock-mcp"
MCP_AUTH_TOKEN = "eyJhbGciOiJSU0EtT0FFUC0yNTYiLCJlbmMiOiJBMjU2R0NNIn0.KrnuUKUJlOe9HIwT9uOByaEtII7vlGLZ7v8p_7BOufljpBhlz0qg84fEYVvnU2a1sVhWTBY6POKZylo99gdZ4YP_5x_YuM0aD73Lf8abC0p_Hk3GnBYdqWa7wBNNwtyOZuMXVnl_0bAogiiUYLYXZEha5DqrXMWoUFBMiSk7mScM_F4m2NOocQgQ1Y9fP4SAEL-6e32vlf6aJNv7w6lU1CMsX4sViXSSX4_89jYePF8N8XTkm0W3XBZnEfa9VFUDSDoTrGfhIz1hyArtKoShvDkwNbAOpNMo6aV5rokvXafwxJJ3nmhmeolMXdQVf1sNARIZHCLAmAKy6a6LZN79Jw.r-V-W7hxsypGPhYD._2_o00wdPszL6JvHUEbb3jmJfUvrkd9zxD5JQtj6779GJ097R8I5Bft5fUt24HIgTB6s0KJuAd67eucYc1yAy3WSw4ky-aorr234CZLTMCtV5epQbP9EAeWDf2mzGx83F4j_wjq-D6m0Od_216Z2ujB6DAge7QpACUX2bSLv7aVEVTJxOR-5nFNvMFYh6AXTX69-6HkinL1QqFmxfku9IpZW6eD3L76Gsncnn2d3hgSMlYTsyVQBx-Unh6-zsJrVcPQis4Med1lpXsu0F96DeaZN93Wln2QhJZzOCw.RBppBH7aQYdO1nsSlEb0Vg"

MARKET_FIELDS = [
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "volume",
    "amt",
    "turn",
    "mkt_cap_ard",
    "cum_adjustfactor",
]
INDUSTRY_FIELDS = ["industry_sw", "industry_sw1", "industry_sw2", "industry_sw3"]
IPO_DELIST_FIELDS = ["ipo_date", "delist_date"]
ST_FIELDS = ["is_st"]
FIN_FIELDS = [
    "pe_ttm",
    "pb_lf",
    "ps_ttm",
    "yoy_tr",
    "yoyprofit",
    "roe_ttm",
    "debttoassets",
    "ocftoprofit",
    "val_market_cap",
]

MARKET_OPTIONS = "PriceAdj:F,Days:Tradedays"
INDUSTRY_OPTIONS = "Days:Tradedays"
ST_OPTIONS = "Days:Tradedays"
FIN_OPTIONS = "Period:Q,Days:Tradedays"
IPO_OPTIONS = ""

# 常见同义列名 -> 标准列名
ALIASES_TO_STANDARD = {
    "thscode": "code",
    "ts_code": "code",
    "stock_code": "code",
    "symbol": "code",
    "sec_code": "code",
    "wind_code": "code",
    "股票代码": "code",
    "trade_date": "trade_date",
    "date": "trade_date",
    "time": "trade_date",
    "datetime": "trade_date",
    "timestamp": "trade_date",
    "交易日期": "trade_date",
    "open": "open",
    "ths_open_price_stock": "open",
    "high": "high",
    "ths_high_price_stock": "high",
    "low": "low",
    "ths_low_price_stock": "low",
    "close": "close",
    "ths_close_price_stock": "close",
    "pre_close": "pre_close",
    "ths_pre_close_stock": "pre_close",
    "vol": "volume",
    "volume": "volume",
    "ths_vol_stock": "volume",
    "amount": "amt",
    "amt": "amt",
    "ths_amt_stock": "amt",
    "turnover_rate": "turn",
    "turn": "turn",
    "ths_turnover_ratio_stock": "turn",
    "adjfactor": "cum_adjustfactor",
    "cum_adj_factor": "cum_adjustfactor",
    "ths_cum_adj_factor_stock": "cum_adjustfactor",
    "ths_total_mv_stock": "mkt_cap_ard",
    "industry_sw": "industry_sw",
    "ths_sw_industry_name_stock": "industry_sw",
    "industry_sw1": "industry_sw1",
    "ths_sw_industry_name_l1_stock": "industry_sw1",
    "industry_sw2": "industry_sw2",
    "ths_sw_industry_name_l2_stock": "industry_sw2",
    "industry_sw3": "industry_sw3",
    "ths_sw_industry_name_l3_stock": "industry_sw3",
    "ipo_date": "ipo_date",
    "ths_ipo_date_stock": "ipo_date",
    "delist_date": "delist_date",
    "ths_delist_date_stock": "delist_date",
    "risk_st": "is_st",
    "is_st": "is_st",
    "ths_is_st_stock": "is_st",
    "ths_risk_warning_stock": "is_st",
    "pe_ttm": "pe_ttm",
    "ths_pe_ttm_stock": "pe_ttm",
    "pb_lf": "pb_lf",
    "ths_pb_mrq_stock": "pb_lf",
    "ps_ttm": "ps_ttm",
    "ths_ps_ttm_stock": "ps_ttm",
    "yoy_tr": "yoy_tr",
    "ths_oper_rev_yoy_stock": "yoy_tr",
    "yoyprofit": "yoyprofit",
    "ths_netprofit_yoy_stock": "yoyprofit",
    "roe_ttm": "roe_ttm",
    "ths_roe_ttm_stock": "roe_ttm",
    "debttoassets": "debttoassets",
    "ths_debt_to_assets_stock": "debttoassets",
    "ocftoprofit": "ocftoprofit",
    "ths_ocf_to_profit_stock": "ocftoprofit",
    "val_market_cap": "val_market_cap",
}

EXPECTED_FIELD_ALIASES = {
    "mkt_cap_ard": ["val_market_cap", "ths_total_mv_stock"],
    "val_market_cap": ["mkt_cap_ard", "ths_total_mv_stock"],
}

_TOOL_NAME_CACHE: Dict[str, List[str]] = {}
_TOOLS_LIST_CACHE: Optional[List[str]] = None


def log(msg: str) -> None:
    print(f"[iFinDDownload] {msg}")


def ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path)


def read_parquet_if_exists(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_parquet(path)
    return pd.DataFrame()


def get_downloaded_codes(path: str, code_column: str = "code") -> set:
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


def merge_long_df(existing_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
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


def append_to_parquet(path: str, new_df: pd.DataFrame, data_type: str) -> pd.DataFrame:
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


def chunked(items: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _safe_json_loads(text: str) -> Optional[Any]:
    if not isinstance(text, str):
        return None
    txt = text.strip()
    if not txt:
        return None
    try:
        return json.loads(txt)
    except Exception:
        pass

    for left, right in [("{", "}"), ("[", "]")]:
        lidx = txt.find(left)
        ridx = txt.rfind(right)
        if lidx >= 0 and ridx > lidx:
            candidate = txt[lidx:ridx + 1]
            try:
                return json.loads(candidate)
            except Exception:
                continue
    return None


def mcp_request(payload: Dict[str, Any], timeout: int = 30, max_retry: int = 3, retry_sleep: int = 2) -> Dict[str, Any]:
    if not MCP_AUTH_TOKEN:
        raise RuntimeError("未检测到 MCP 鉴权令牌，请设置 IFIND_MCP_AUTH_TOKEN。")

    headers = {
        "Authorization": MCP_AUTH_TOKEN,
        "Content-Type": "application/json",
    }

    last_err = None
    for _ in range(max_retry):
        try:
            resp = requests.post(MCP_URL, headers=headers, json=payload, timeout=timeout, stream=True)
            resp.raise_for_status()

            try:
                return resp.json()
            except Exception:
                text = resp.text or ""

                last_obj = None
                for line in text.splitlines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_text = line[len("data:"):].strip()
                    if not data_text or data_text == "[DONE]":
                        continue
                    parsed = _safe_json_loads(data_text)
                    if parsed is not None:
                        last_obj = parsed
                if isinstance(last_obj, dict):
                    return last_obj

                parsed_text = _safe_json_loads(text)
                if isinstance(parsed_text, dict):
                    return parsed_text

                raise RuntimeError("MCP响应非JSON，无法解析")
        except Exception as e:
            last_err = str(e)
            time.sleep(retry_sleep)
    raise RuntimeError(f"MCP接口调用失败: {last_err}")


def _extract_mcp_payload(obj: Any) -> Any:
    if obj is None:
        return None

    if isinstance(obj, list):
        return obj

    if isinstance(obj, dict):
        if obj.get("error"):
            raise RuntimeError(f"MCP返回错误: {obj.get('error')}")

        for k in ["data", "rows", "items"]:
            if k in obj:
                return obj[k]

        if "result" in obj:
            payload = _extract_mcp_payload(obj["result"])
            if payload is not None:
                return payload

        if "content" in obj and isinstance(obj["content"], list):
            for item in obj["content"]:
                if isinstance(item, dict):
                    if "json" in item:
                        payload = _extract_mcp_payload(item["json"])
                        if payload is not None:
                            return payload
                    if "text" in item and isinstance(item["text"], str):
                        parsed = _safe_json_loads(item["text"])
                        if parsed is not None:
                            payload = _extract_mcp_payload(parsed)
                            if payload is not None:
                                return payload

        return obj

    if isinstance(obj, str):
        parsed = _safe_json_loads(obj)
        if parsed is not None:
            return _extract_mcp_payload(parsed)

    return None


def _payload_to_dataframe(payload: Any) -> pd.DataFrame:
    if payload is None:
        return pd.DataFrame()

    if isinstance(payload, pd.DataFrame):
        return payload.copy()

    if isinstance(payload, list):
        if len(payload) == 0:
            return pd.DataFrame()
        if all(isinstance(x, dict) for x in payload):
            return pd.DataFrame(payload)
        if all(not isinstance(x, (list, dict)) for x in payload):
            return pd.DataFrame({"value": payload})
        return pd.DataFrame(payload)

    if isinstance(payload, dict):
        if all(isinstance(v, list) for v in payload.values()):
            try:
                return pd.DataFrame(payload)
            except Exception:
                pass
        return pd.DataFrame([payload])

    return pd.DataFrame()


def _standardize_columns(df: pd.DataFrame, expected_fields: List[str]) -> pd.DataFrame:
    out = df.copy()
    rename_map = {}

    for col in out.columns:
        key = str(col).strip()
        std = ALIASES_TO_STANDARD.get(key)
        if std is None:
            std = ALIASES_TO_STANDARD.get(key.lower())
        if std is not None:
            rename_map[col] = std

    if rename_map:
        out = out.rename(columns=rename_map)

    for target_col in expected_fields:
        if target_col in out.columns:
            continue
        alias_list = EXPECTED_FIELD_ALIASES.get(target_col, [])
        for alias_col in alias_list:
            if alias_col in out.columns:
                out = out.rename(columns={alias_col: target_col})
                break

    for target_col in expected_fields:
        if target_col not in out.columns:
            out[target_col] = pd.NA

    return out


def _set_time_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    candidates = ["trade_date", "date", "time", "datetime", "timestamp", "交易日期", "日期"]

    if isinstance(out.index, pd.DatetimeIndex):
        return out.sort_index()

    for c in candidates:
        if c in out.columns:
            idx = pd.to_datetime(out[c], errors="coerce")
            if idx.notna().any():
                out.index = idx
                return out.sort_index()
    return out


def _normalize_st_series(s: pd.Series) -> pd.Series:
    if s is None or s.empty:
        return s

    def _to_flag(x: Any) -> int:
        if pd.isna(x):
            return 0
        if isinstance(x, (int, float)):
            return 1 if float(x) != 0 else 0
        txt = str(x).strip().upper()
        if txt in {"1", "Y", "YES", "TRUE", "ST", "*ST", "是"}:
            return 1
        return 0

    return s.map(_to_flag)


def _first_valid(series: pd.Series) -> Optional[Any]:
    if series is None or series.empty:
        return None
    valid = series.dropna()
    if valid.empty:
        return None
    return valid.iloc[0]


def _list_mcp_tools() -> List[str]:
    global _TOOLS_LIST_CACHE

    if _TOOLS_LIST_CACHE is not None:
        return _TOOLS_LIST_CACHE

    payload_variants = [
        {"jsonrpc": "2.0", "id": "1", "method": "tools/list", "params": {}},
        {"method": "tools/list", "params": {}},
        {"action": "tools/list"},
    ]

    names: List[str] = []
    for payload in payload_variants:
        try:
            res = mcp_request(payload)
            data = _extract_mcp_payload(res)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "name" in item:
                        names.append(str(item["name"]))
                    elif isinstance(item, str):
                        names.append(item)
            elif isinstance(data, dict) and "tools" in data and isinstance(data["tools"], list):
                for item in data["tools"]:
                    if isinstance(item, dict) and "name" in item:
                        names.append(str(item["name"]))
        except Exception:
            continue

    uniq = []
    seen = set()
    for n in names:
        if n not in seen:
            seen.add(n)
            uniq.append(n)

    _TOOLS_LIST_CACHE = uniq
    return _TOOLS_LIST_CACHE


def _resolve_tools(kind: str) -> List[str]:
    if kind in _TOOL_NAME_CACHE:
        return _TOOL_NAME_CACHE[kind]

    env_map = {
        "all_a": "IFIND_MCP_TOOL_ALL_A",
        "market": "IFIND_MCP_TOOL_MARKET",
        "industry": "IFIND_MCP_TOOL_INDUSTRY",
        "ipo_delist": "IFIND_MCP_TOOL_IPO_DELIST",
        "st": "IFIND_MCP_TOOL_ST",
        "financial": "IFIND_MCP_TOOL_FINANCIAL",
    }

    keywords_map = {
        "all_a": [["all", "a", "stock"], ["stock", "pool"]],
        "market": [["history", "quote"], ["market", "quote"], ["kline"]],
        "industry": [["industry"], ["sw", "industry"]],
        "ipo_delist": [["ipo"], ["delist"], ["list", "date"]],
        "st": [["st"], ["risk", "warning"]],
        "financial": [["financial"], ["ttm"], ["factor"]],
    }

    default_map = {
        "all_a": ["all_a_stocks"],
        "market": ["history_quotes"],
        "industry": ["industry_history"],
        "ipo_delist": ["ipo_delist_info"],
        "st": ["st_status_history"],
        "financial": ["financial_ttm_history"],
    }

    resolved: List[str] = []
    env_key = env_map.get(kind)
    if env_key:
        env_tool = os.getenv(env_key, "").strip()
        if env_tool:
            resolved.append(env_tool)

    tools = _list_mcp_tools()
    if tools:
        tool_lowers = [(name, name.lower()) for name in tools]
        for kw_group in keywords_map.get(kind, []):
            for name, lname in tool_lowers:
                if all(kw in lname for kw in kw_group) and name not in resolved:
                    resolved.append(name)

    for d in default_map.get(kind, []):
        if d not in resolved:
            resolved.append(d)

    _TOOL_NAME_CACHE[kind] = resolved
    return resolved


def _call_tool(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    payload_variants = [
        {
            "jsonrpc": "2.0",
            "id": str(int(time.time() * 1000)),
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        },
        {
            "jsonrpc": "2.0",
            "id": str(int(time.time() * 1000)),
            "method": tool_name,
            "params": arguments,
        },
        {"name": tool_name, "arguments": arguments},
        {"tool": tool_name, "arguments": arguments},
    ]

    last_err = None
    for payload in payload_variants:
        try:
            res = mcp_request(payload)
            return res
        except Exception as e:
            last_err = str(e)
            continue

    raise RuntimeError(f"MCP工具调用失败: tool={tool_name}, err={last_err}")


def _build_args_variants(code: str, start: str, end: str, fields: List[str], options: str) -> List[Dict[str, Any]]:
    field_str = ",".join(fields)

    variants = [
        {
            "code": code,
            "start_date": start,
            "end_date": end,
            "fields": fields,
            "options": options,
        },
        {
            "code": code,
            "start_date": start,
            "end_date": end,
            "fields": field_str,
            "options": options,
        },
        {
            "symbol": code,
            "start": start,
            "end": end,
            "indicators": fields,
            "options": options,
        },
        {
            "symbol": code,
            "start": start,
            "end": end,
            "indicators": field_str,
            "options": options,
        },
        {
            "codes": [code],
            "start_date": start,
            "end_date": end,
            "fields": fields,
            "options": options,
        },
    ]

    cleaned = []
    for item in variants:
        if item.get("options", "") == "":
            item = dict(item)
            item.pop("options", None)
        cleaned.append(item)
    return cleaned


def _query_history_one_code(kind: str, code: str, fields: List[str], start: str, end: str, options: str) -> pd.DataFrame:
    tool_candidates = _resolve_tools(kind)
    arg_variants = _build_args_variants(code, start, end, fields, options)

    last_err = None
    for tool_name in tool_candidates:
        for args in arg_variants:
            try:
                res = _call_tool(tool_name, args)
                payload = _extract_mcp_payload(res)
                df = _payload_to_dataframe(payload)
                if df.empty:
                    continue

                df = _standardize_columns(df, fields)
                df = _set_time_index(df)
                if "code" not in df.columns:
                    df["code"] = str(code)

                return df
            except Exception as e:
                last_err = str(e)
                continue

    raise RuntimeError(f"MCP历史查询失败，kind={kind}, code={code}, err={last_err}")


def _extract_codes(payload: Any) -> List[str]:
    if payload is None:
        return []

    if isinstance(payload, list):
        if len(payload) == 0:
            return []
        if all(not isinstance(x, dict) for x in payload):
            return [str(x).strip() for x in payload if str(x).strip()]

        out = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            for key in ["code", "thscode", "ts_code", "symbol", "stock_code", "wind_code"]:
                if key in item and str(item[key]).strip():
                    out.append(str(item[key]).strip())
                    break
        return sorted(list(set(out)))

    if isinstance(payload, dict):
        for key in ["code", "codes", "thscode", "ts_code", "symbol", "stock_list"]:
            val = payload.get(key)
            if isinstance(val, list):
                return sorted(list(set([str(x).strip() for x in val if str(x).strip()])))

    return []


def get_all_a_stocks(date: str) -> List[str]:
    tool_candidates = _resolve_tools("all_a")
    args_variants = [
        {"date": date},
        {"trade_date": date},
        {"as_of_date": date},
        {"end_date": date},
    ]

    for tool_name in tool_candidates:
        for args in args_variants:
            try:
                res = _call_tool(tool_name, args)
                payload = _extract_mcp_payload(res)
                codes = _extract_codes(payload)
                if codes:
                    return codes
            except Exception:
                continue

    local_market_path = os.path.join(DATA_DIR, "market_data.parquet")
    if os.path.exists(local_market_path):
        local_df = pd.read_parquet(local_market_path)
        if "code" in local_df.columns:
            codes = local_df["code"].dropna().astype(str).unique().tolist()
            if codes:
                log("[警告] MCP全A股票池接口失败，已回退为本地历史行情代码集合。")
                return sorted(codes)

    raise RuntimeError("全A股票池获取失败。请设置 IFIND_MCP_TOOL_ALL_A 指向正确工具名。")


def download_market_data(stock_list: List[str], start: str, end: str, save_path: Optional[str] = None) -> pd.DataFrame:
    all_parts = []
    total = len(stock_list)

    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载行情数据: 第{bidx}批，股票数={len(batch)}")
        batch_parts = []

        for idx, code in enumerate(batch, start=1):
            try:
                df = _query_history_one_code("market", code, MARKET_FIELDS, start, end, MARKET_OPTIONS)
            except Exception as e:
                log(f"[警告] 行情下载失败，code={code}，错误: {e}")
                continue

            if df.empty:
                continue

            df["code"] = str(code)
            df = _standardize_columns(df, MARKET_FIELDS)
            batch_parts.append(df[MARKET_FIELDS + ["code"]])

            if idx % 20 == 0:
                done = min((bidx - 1) * BATCH_SIZE + idx, total)
                log(f"行情进度: 当前批次{idx}/{len(batch)}，总进度约{done}/{total}")

        if batch_parts:
            batch_df = pd.concat(batch_parts, axis=0).sort_index()
            if save_path:
                append_to_parquet(save_path, batch_df, "market")
            else:
                all_parts.append(batch_df)

    if save_path:
        return read_parquet_if_exists(save_path)

    if not all_parts:
        return pd.DataFrame(columns=MARKET_FIELDS + ["code"])

    return pd.concat(all_parts, axis=0).sort_index()


def download_industry_data(stock_list: List[str], start: str, end: str, save_path: Optional[str] = None) -> pd.DataFrame:
    all_parts = []
    total = len(stock_list)

    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载行业数据: 第{bidx}批，股票数={len(batch)}")
        batch_parts = []

        for idx, code in enumerate(batch, start=1):
            try:
                df = _query_history_one_code("industry", code, INDUSTRY_FIELDS, start, end, INDUSTRY_OPTIONS)
            except Exception as e:
                log(f"[警告] 行业下载失败，code={code}，错误: {e}")
                continue

            if df.empty:
                continue

            if "industry_sw" not in df.columns and "industry_sw1" in df.columns:
                df["industry_sw"] = df["industry_sw1"]

            df["code"] = str(code)
            df = _standardize_columns(df, INDUSTRY_FIELDS)
            batch_parts.append(df[INDUSTRY_FIELDS + ["code"]])

            if idx % 20 == 0:
                done = min((bidx - 1) * BATCH_SIZE + idx, total)
                log(f"行业进度: 当前批次{idx}/{len(batch)}，总进度约{done}/{total}")

        if batch_parts:
            batch_df = pd.concat(batch_parts, axis=0).sort_index()
            if save_path:
                append_to_parquet(save_path, batch_df, "industry")
            else:
                all_parts.append(batch_df)

    if save_path:
        return read_parquet_if_exists(save_path)

    if not all_parts:
        return pd.DataFrame(columns=INDUSTRY_FIELDS + ["code"])

    return pd.concat(all_parts, axis=0).sort_index()


def download_ipo_delist(stock_list: List[str], start: str, end: str, save_path: Optional[str] = None) -> pd.DataFrame:
    rows = []
    total = len(stock_list)

    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载IPO/退市数据: 第{bidx}批，股票数={len(batch)}")
        batch_rows = []

        for idx, code in enumerate(batch, start=1):
            ipo_val = None
            delist_val = None

            try:
                df = _query_history_one_code("ipo_delist", code, IPO_DELIST_FIELDS, start, end, IPO_OPTIONS)
                if not df.empty:
                    df = _standardize_columns(df, IPO_DELIST_FIELDS)
                    if "ipo_date" in df.columns:
                        ipo_val = _first_valid(df["ipo_date"])
                    if "delist_date" in df.columns:
                        delist_val = _first_valid(df["delist_date"])
            except Exception as e:
                log(f"[警告] IPO/退市下载失败，code={code}，错误: {e}")

            batch_rows.append({"code": str(code), "ipo_date": ipo_val, "delist_date": delist_val})

            if idx % 20 == 0:
                done = min((bidx - 1) * BATCH_SIZE + idx, total)
                log(f"IPO/退市进度: 当前批次{idx}/{len(batch)}，总进度约{done}/{total}")

        if batch_rows:
            batch_df = pd.DataFrame(batch_rows).set_index("code")
            if save_path:
                append_to_parquet(save_path, batch_df, "ipo_delist")
            else:
                rows.extend(batch_rows)

    if save_path:
        return read_parquet_if_exists(save_path)

    return pd.DataFrame(rows).set_index("code")


def download_st_status(stock_list: List[str], start: str, end: str, save_path: Optional[str] = None) -> pd.DataFrame:
    series_list = []
    total = len(stock_list)

    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载ST状态数据: 第{bidx}批，股票数={len(batch)}")
        batch_series = []

        for idx, code in enumerate(batch, start=1):
            try:
                df = _query_history_one_code("st", code, ST_FIELDS, start, end, ST_OPTIONS)
            except Exception as e:
                log(f"[警告] ST下载失败，code={code}，错误: {e}")
                continue

            if df.empty or "is_st" not in df.columns:
                continue

            df = _set_time_index(df)
            ser = _normalize_st_series(df["is_st"])
            ser.index = pd.to_datetime(df.index, errors="coerce")
            ser.name = str(code)
            batch_series.append(ser)

            if idx % 20 == 0:
                done = min((bidx - 1) * BATCH_SIZE + idx, total)
                log(f"ST进度: 当前批次{idx}/{len(batch)}，总进度约{done}/{total}")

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


def download_financial_ttm(stock_list: List[str], start: str, end: str, save_path: Optional[str] = None) -> pd.DataFrame:
    all_parts = []
    total = len(stock_list)

    for bidx, batch in enumerate(chunked(stock_list, BATCH_SIZE), start=1):
        log(f"下载财务TTM数据: 第{bidx}批，股票数={len(batch)}")
        batch_parts = []

        for idx, code in enumerate(batch, start=1):
            try:
                df = _query_history_one_code("financial", code, FIN_FIELDS, start, end, FIN_OPTIONS)
            except Exception as e:
                log(f"[警告] 财务TTM下载失败，code={code}，错误: {e}")
                continue

            if df.empty:
                continue

            df["code"] = str(code)
            df = _standardize_columns(df, FIN_FIELDS)
            batch_parts.append(df[FIN_FIELDS + ["code"]])

            if idx % 20 == 0:
                done = min((bidx - 1) * BATCH_SIZE + idx, total)
                log(f"财务进度: 当前批次{idx}/{len(batch)}，总进度约{done}/{total}")

        if batch_parts:
            batch_df = pd.concat(batch_parts, axis=0).sort_index()
            if save_path:
                append_to_parquet(save_path, batch_df, "financial")
            else:
                all_parts.append(batch_df)

    if save_path:
        return read_parquet_if_exists(save_path)

    if not all_parts:
        return pd.DataFrame(columns=FIN_FIELDS + ["code"])

    return pd.concat(all_parts, axis=0).sort_index()


def validate_download_result(
    market_df: pd.DataFrame,
    ipo_delist_df: pd.DataFrame,
    st_df: pd.DataFrame,
    fin_df: pd.DataFrame,
    industry_df: pd.DataFrame,
) -> None:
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
        if all(c in market_df.columns for c in market_key_cols):
            miss_rate = market_df[market_key_cols].isna().mean().to_dict()
            log(f"market_data 关键字段缺失率: {miss_rate}")


def main() -> None:
    ensure_dir(DATA_DIR)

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


if __name__ == "__main__":
    main()
