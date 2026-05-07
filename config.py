"""
量化多因子策略配置文件
集中管理所有硬编码参数，实现参数配置化
"""

# ===================== 数据读取与清洗配置 =====================

# 数据下载开关
RUN_DOWNLOAD = False
RUN_CLEANING = True
SAVE_INTERMEDIATE = True

# 股票过滤参数
LISTING_DAYS_FILTER = 252  # 上市天数过滤（满1年）
LIQUIDITY_THRESHOLD = 100000000  # 日均成交额>1亿（滚动252天）
TURNOVER_THRESHOLD = 0.001  # 换手率过滤阈值

# ST/退市股过滤规则
ST_FILTER_PATTERN = r'ST|退'  # ST、*ST、退市股名称过滤

# ===================== 因子处理配置 =====================

# 中性化配置
NEUTRALIZATION_STYLES = ['market_cap', 'industry', 'volatility', 'momentum']

# 标准化配置
ROLLING_STANDARDIZE_WINDOW = 252  # 滚动标准化窗口

# VIF检查因子
VIF_FEATURES = ["PE_clean_std", "PB_clean_std", "ROE_clean_std"]

# ===================== 模型训练配置 =====================

# 滚动训练参数
TRAIN_WINDOW = 252  # 训练窗口长度
TEST_RATIO = 0.3  # 样本外测试比例

# 训练参数敏感性检验
TRAIN_WINDOWS_SENSITIVITY = [180, 252, 360]  # 参数敏感性检验窗口

# ===================== 回测配置 =====================

# 交易成本参数
COST_RATE = 0.0003  # 手续费率
SLIPPAGE_BASE = 0.001  # 基础滑点（备用）
USE_DYNAMIC_SLIPPAGE = True  # 使用动态滑点模型

# 非线性滑点模型参数
SLIPPAGE_LARGE_CAP_THRESHOLD = 500e8  # 大盘股阈值
SLIPPAGE_MID_CAP_THRESHOLD = 100e8   # 中盘股阈值
SLIPPAGE_SMALL_CAP_BASE = 0.002      # 小盘股基础滑点
SLIPPAGE_MID_CAP_BASE = 0.001        # 中盘股基础滑点
SLIPPAGE_LARGE_CAP_BASE = 0.0005     # 大盘股基础滑点

# 仓位控制参数
STOCK_MAX_WEIGHT = 0.05      # 单票权重上限5%
INDUSTRY_MAX_WEIGHT = 0.20   # 行业权重上限20%

# 分层回测参数
QUANTILE = 10  # 十分层回测

# ===================== 稳健性检验配置 =====================

# 分市值组检验
MARKET_CAP_QUANTILES = [0.3, 0.7]  # 小盘股<30%，中盘股30%-70%，大盘股>70%

# 参数敏感性检验
COST_SENSITIVITY_PARAMS = [
    (0.0002, 0.0005),  # 低费率组合
    (0.0003, 0.0010),  # 标准费率组合
    (0.0005, 0.0015)   # 高费率组合
]

QUANTILE_SENSITIVITY = [5, 10, 15]  # 分层敏感性检验

# IC衰减检验
IC_DECAY_HORIZONS = (1, 5, 10, 20)  # 因子有效期检验

# ===================== 路径配置 =====================

import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 数据路径
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

# 结果路径
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
RESULTS_FIG_DIR = os.path.join(RESULTS_DIR, "figures")
RESULTS_TABLE_DIR = os.path.join(RESULTS_DIR, "tables")

# 日志路径
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# 报告路径
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

# ===================== 日志配置 =====================

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

# ===================== 性能指标阈值 =====================

# 最小样本天数
MIN_SAMPLE_DAYS = 20
MIN_VALID_CAP_DATA = 100  # 分市值检验最小有效数据量

# 滑点边界限制
SLIPPAGE_MIN = 0.0001  # 最小滑点0.01%
SLIPPAGE_MAX = 0.05    # 最大滑点5%

# 换手率边界
TURNOVER_MIN = 0.0     # 最小换手率
TURNOVER_MAX = 1.0     # 最大换手率100%

# ===================== 行业中性配置 =====================

# 行业中性分层参数
INDUSTRY_NEUTRAL_TOP_N = 50  # 行业中性选股数量

# ===================== 市场环境划分 =====================

# 牛熊市划分参数
BULL_MARKET_THRESHOLD = 0.15   # 牛市阈值（120日累计收益>15%）
BEAR_MARKET_THRESHOLD = -0.10  # 熊市阈值（120日累计收益<-10%）
MARKET_REGIME_WINDOW = 120     # 市场环境判断窗口

# ===================== 异常处理配置 =====================

# 数据质量检查
MAX_CROSS_SECTION_NA_RATIO = 0.5  # 横截面最大缺失值比例
MIN_VALID_STOCKS_PER_DAY = 10     # 每日最少有效股票数

# 回测边界保护
MIN_NAV_LENGTH = 20               # 最小净值曲线长度
MIN_DAILY_RET_COUNT = 10          # 最小日收益数据量