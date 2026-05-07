"""
MCP字段映射配置文件
根据 find_field_mapping_helper.py 运行结果生成
"""

FIELD_MAPPING = {
    "market": {
        "description": "行情数据（需要权限，当前403 Forbidden）",
        "standard_fields": ["open", "high", "low", "close", "pre_close", "volume", "amt", "turn", "mkt_cap_ard", "cum_adjustfactor"],
        "mcp_fields": [],
        "mapping": {}
    },
    
    "industry": {
        "description": "行业信息",
        "standard_fields": ["industry_sw", "industry_sw1", "industry_sw2", "industry_sw3"],
        "mcp_fields": ["证券代码", "证券简称", "首发上市日期", "所属申万行业", "所属同花顺行业", "竞争公司", "可比公司"],
        "mapping": {
            "industry_sw": "所属申万行业",
        }
    },
    
    "ipo_delist": {
        "description": "IPO/退市信息",
        "standard_fields": ["ipo_date", "delist_date"],
        "mcp_fields": ["证券代码", "证券简称", "首发上市日期"],
        "mapping": {
            "ipo_date": "首发上市日期",
        }
    },
    
    "st": {
        "description": "ST状态",
        "standard_fields": ["is_st"],
        "mcp_fields": ["证券代码", "证券简称", "是否属于风险警示板"],
        "mapping": {
            "is_st": "是否属于风险警示板",
        }
    },
    
    "financial": {
        "description": "财务数据",
        "standard_fields": ["pe_ttm", "pb_lf", "ps_ttm", "yoy_tr", "yoyprofit", "roe_ttm", "debttoassets", "ocftoprofit", "val_market_cap"],
        "mcp_fields": [
            "证券代码", "证券简称", "市销率(PS,TTM)", "资产负债率（单位：%）", 
            "营业总收入(同比增长率)（单位：%）", "资产负债率-母公司（单位：%）", 
            "净资产收益率ROE(TTM)（单位：%）", "总市值（单位：元）", 
            "市净率(PB,最新)", "市盈率(PE,TTM)", 
            "经营活动产生的现金流量净额／营业利润(TTM)（单位：%）", 
            "经营活动产生的现金流量净额／经营活动净收益", 
            "市盈率(PE，扣除非经常性损益TTM)", "营业收入(同比增长率)（单位：%）"
        ],
        "mapping": {
            "pe_ttm": "市盈率(PE,TTM)",
            "pb_lf": "市净率(PB,最新)",
            "ps_ttm": "市销率(PS,TTM)",
            "yoy_tr": "营业总收入(同比增长率)（单位：%）",
            "yoyprofit": "营业收入(同比增长率)（单位：%）",
            "roe_ttm": "净资产收益率ROE(TTM)（单位：%）",
            "debttoassets": "资产负债率（单位：%）",
            "ocftoprofit": "经营活动产生的现金流量净额／营业利润(TTM)（单位：%）",
            "val_market_cap": "总市值（单位：元）",
        }
    },
}

MCP_TOOL_MAPPING = {
    "market": "get_stock_quote",
    "industry": "get_stock_info",
    "ipo_delist": "get_stock_events",
    "st": "get_stock_info",
    "financial": "get_stock_financials",
}

def print_field_mapping():
    print("\n==== MCP字段映射表 ====\n")
    for kind, config in FIELD_MAPPING.items():
        print(f"【{kind}】{config['description']}")
        print(f"  标准字段: {config['standard_fields']}")
        print(f"  MCP字段: {config['mcp_fields']}")
        print(f"  字段映射:")
        for std, mcp in config['mapping'].items():
            print(f"    {std} -> {mcp}")
        print()

if __name__ == "__main__":
    print_field_mapping()
