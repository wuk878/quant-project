
"""
MCP HTTP接口字段映射辅助脚本
用法：直接运行本脚本，自动遍历所有标准字段，实际请求MCP，打印每组字段的实际返回字段名，辅助你确定正确字段。
"""

import os
import time
import json
import requests
import pandas as pd

# MCP配置
MCP_URL = "https://api-mcp.51ifind.com:8643/ds-mcp-servers/hexin-ifind-ds-stock-mcp"
MCP_AUTH_TOKEN = "eyJhbGciOiJSU0EtT0FFUC0yNTYiLCJlbmMiOiJBMjU2R0NNIn0.KrnuUKUJlOe9HIwT9uOByaEtII7vlGLZ7v8p_7BOufljpBhlz0qg84fEYVvnU2a1sVhWTBY6POKZylo99gdZ4YP_5x_YuM0aD73Lf8abC0p_Hk3GnBYdqWa7wBNNwtyOZuMXVnl_0bAogiiUYLYXZEha5DqrXMWoUFBMiSk7mScM_F4m2NOocQgQ1Y9fP4SAEL-6e32vlf6aJNv7w6lU1CMsX4sViXSSX4_89jYePF8N8XTkm0W3XBZnEfa9VFUDSDoTrGfhIz1hyArtKoShvDkwNbAOpNMo6aV5rokvXafwxJJ3nmhmeolMXdQVf1sNARIZHCLAmAKy6a6LZN79Jw.r-V-W7hxsypGPhYD._2_o00wdPszL6JvHUEbb3jmJfUvrkd9zxD5JQtj6779GJ097R8I5Bft5fUt24HIgTB6s0KJuAd67eucYc1yAy3WSw4ky-aorr234CZLTMCtV5epQbP9EAeWDf2mzGx83F4j_wjq-D6m0Od_216Z2ujB6DAge7QpACUX2bSLv7aVEVTJxOR-5nFNvMFYh6AXTX69-6HkinL1QqFmxfku9IpZW6eD3L76Gsncnn2d3hgSMlYTsyVQBx-Unh6-zsJrVcPQis4Med1lpXsu0F96DeaZN93Wln2QhJZzOCw.RBppBH7aQYdO1nsSlEb0Vg"

# 测试股票代码（贵州茅台，A股通用）
TEST_CODE = "600519.SH"
START_DATE = "2024-01-01"
END_DATE = "2024-01-31"

# 字段定义（与find_data_download.py保持一致）
MARKET_FIELDS = [
    "open", "high", "low", "close", "pre_close", "volume", "amt", "turn", "mkt_cap_ard", "cum_adjustfactor"
]
INDUSTRY_FIELDS = ["industry_sw", "industry_sw1", "industry_sw2", "industry_sw3"]
IPO_DELIST_FIELDS = ["ipo_date", "delist_date"]
ST_FIELDS = ["is_st"]
FIN_FIELDS = [
    "pe_ttm", "pb_lf", "ps_ttm", "yoy_tr", "yoyprofit", "roe_ttm", "debttoassets", "ocftoprofit", "val_market_cap"
]

OPTIONS_MAP = {
    "market": "PriceAdj:F,Days:Tradedays",
    "industry": "Days:Tradedays",
    "ipo_delist": "",
    "st": "Days:Tradedays",
    "financial": "Period:Q,Days:Tradedays",
}

KIND_FIELDS = [
    ("market", MARKET_FIELDS),
    ("industry", INDUSTRY_FIELDS),
    ("ipo_delist", IPO_DELIST_FIELDS),
    ("st", ST_FIELDS),
    ("financial", FIN_FIELDS),
]

def mcp_request(payload, timeout=30):
    if not MCP_AUTH_TOKEN:
        raise RuntimeError("未检测到 MCP 鉴权令牌，请设置 IFIND_MCP_AUTH_TOKEN 环境变量。")
    headers = {
        "Authorization": MCP_AUTH_TOKEN,
        "Content-Type": "application/json",
    }
    resp = requests.post(MCP_URL, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    try:
        return resp.json()
    except Exception:
        text = resp.text or ""
        for line in text.splitlines():
            if line.startswith("data:"):
                data_text = line[len("data:"):].strip()
                try:
                    return json.loads(data_text)
                except Exception:
                    continue
        raise RuntimeError("MCP响应无法解析为JSON")

def extract_payload(obj):
    if obj is None:
        return None
    if isinstance(obj, dict):
        if "result" in obj:
            result = obj["result"]
            if isinstance(result, dict) and "content" in result:
                content = result["content"]
                if isinstance(content, list) and len(content) > 0:
                    text = content[0].get("text", "") if isinstance(content[0], dict) else ""
                    try:
                        text_data = json.loads(text)
                        if "data" in text_data and "answer" in text_data["data"]:
                            answer = text_data["data"]["answer"]
                            lines = answer.split("\n")
                            for line in lines:
                                if line.startswith("|") and "---" not in line:
                                    cols = [col.strip() for col in line.split("|") if col.strip()]
                                    return {"columns": cols}
                    except:
                        pass
            return extract_payload(result)
        for k in ["data", "rows", "items"]:
            if k in obj:
                return obj[k]
        return obj
    if isinstance(obj, list):
        return obj
    return obj

def try_fields(kind, fields, options, tool_name):
    field_str = "、".join(fields)
    
    if tool_name == "get_stock_quote":
        query = f"{TEST_CODE}在{START_DATE}至{END_DATE}期间的{field_str}"
    elif tool_name == "get_stock_info":
        if kind == "st":
            query = f"{TEST_CODE}是否ST、风险警示状态"
        else:
            query = f"{TEST_CODE}的上市时间、所属申万行业"
    elif tool_name == "get_stock_financials":
        query = f"{TEST_CODE}在{START_DATE}的{field_str}"
    elif tool_name == "get_stock_events":
        query = f"{TEST_CODE}的IPO日期、上市日期"
    else:
        query = f"{TEST_CODE}的{field_str}"
    
    args = {"query": query}
    
    payload = {
        "jsonrpc": "2.0",
        "id": str(int(time.time() * 1000)),
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": args},
    }
    
    try:
        print(f"  查询: {query}")
        res = mcp_request(payload)
        data = extract_payload(res)
        if data and isinstance(data, dict) and "columns" in data:
            return data["columns"]
        elif data:
            df = pd.DataFrame(data) if isinstance(data, list) else pd.DataFrame([data])
            if not df.empty:
                return list(df.columns)
    except Exception as e:
        print(f"  错误: {e}")
    
    return []

def main():
    print("\n==== MCP字段映射辅助 ====")
    TOOL_MAP = {
        "market": "get_stock_quote",
        "industry": "get_stock_info",
        "ipo_delist": "get_stock_events",
        "st": "get_stock_info",
        "financial": "get_stock_financials",
    }
    for kind, fields in KIND_FIELDS:
        tool_name = TOOL_MAP[kind]
        options = OPTIONS_MAP[kind]
        print(f"\n【{kind}】工具: {tool_name}")
        print(f"标准字段: {fields}")
        actual_cols = try_fields(kind, fields, options, tool_name)
        if actual_cols:
            print(f"实际返回字段: {actual_cols}")
        else:
            print("未能获取到有效字段，请检查工具名/字段/鉴权/参数")

if __name__ == "__main__":
    main()
