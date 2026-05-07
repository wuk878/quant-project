"""
End-to-end A-share multi-factor pipeline.

Required strict order:
data read -> cleaning -> full-style neutralization -> rolling standardization
-> VIF -> rolling training -> out-of-sample -> layered backtest
-> performance analysis -> robustness tests
"""

from __future__ import annotations

import logging
import os
import traceback
from typing import Dict

import numpy as np
import pandas as pd

from backtest.factor_backtest import (
	backtest_institutional,
	factor_decile_backtest,
	select_top_with_ind_neutral,
	weight_control,
)
from analysis.performance_analysis import (
	analyze_performance_by_period,
	factor_decay_analysis,
	run_robustness_tests,
	analyze_by_market_cap,
	analyze_by_industry,
	parameter_sensitivity_analysis,
)
# from data_process.clean_data import run_clean_data  # 已删除

def load_cleaned_data(clean_dir: str | None = None) -> pd.DataFrame:
    """
    加载清洗后的数据文件
    :param clean_dir: 数据目录路径
    :return: 合并后的清洗数据
    """
    target_dir = clean_dir or os.path.join(PROJECT_ROOT, "data_cleaned")
    train_path = os.path.join(target_dir, "train_data.parquet")
    test_path = os.path.join(target_dir, "test_data.parquet")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing file: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Missing file: {test_path}")

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)

    if "trade_date" in full_df.columns:
        full_df["trade_date"] = pd.to_datetime(full_df["trade_date"], errors="coerce")

    if {"trade_date", "code"}.issubset(full_df.columns):
        full_df = full_df.sort_values(["trade_date", "code"])
        full_df = full_df.drop_duplicates(subset=["trade_date", "code"], keep="last")

    full_df = full_df.reset_index(drop=True)
    logging.info("Loaded cleaned data rows=%s cols=%s", len(full_df), len(full_df.columns))
    return full_df
from data_process.neutralize import apply_full_neutralization
from data_process.standardize import rolling_standardize
from features.vif_check import calc_vif
from model.rolling_train import get_out_of_sample_pred, rolling_train


# Runtime switches
RUN_DOWNLOAD = False
RUN_CLEANING = False  # 跳过数据清洗，使用现有数据
SAVE_INTERMEDIATE = True

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")
INTERMEDIATE_DIR = os.path.join(PROJECT_ROOT, "intermediate")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")


def setup_logging() -> None:
	os.makedirs(LOG_DIR, exist_ok=True)
	log_path = os.path.join(LOG_DIR, "pipeline.log")
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s %(levelname)s %(name)s: %(message)s",
		handlers=[
			logging.FileHandler(log_path, encoding="utf-8"),
			logging.StreamHandler(),
		],
	)


def ensure_output_dirs() -> Dict[str, str]:
	os.makedirs(REPORT_DIR, exist_ok=True)
	os.makedirs(INTERMEDIATE_DIR, exist_ok=True)
	fig_dir = os.path.join(REPORT_DIR, "figures")
	table_dir = os.path.join(REPORT_DIR, "tables")
	os.makedirs(fig_dir, exist_ok=True)
	os.makedirs(table_dir, exist_ok=True)
	return {"fig": fig_dir, "table": table_dir}


def prepare_model_data(df: pd.DataFrame) -> pd.DataFrame:
	"""
	Data alignment and anti-leakage preparation.
	- date alignment
	- dedup
	- no look-ahead in features
	- y generated as next-day return label
	"""
	out = df.copy()

	# Date and key alignment
	if "date" not in out.columns and "trade_date" in out.columns:
		out = out.rename(columns={"trade_date": "date"})
	if "date" not in out.columns or "code" not in out.columns:
		raise ValueError("Input data must include date/trade_date and code.")

	out["date"] = pd.to_datetime(out["date"], errors="coerce")
	out["code"] = out["code"].astype(str)
	out = out.dropna(subset=["date", "code"])
	out = out.sort_values(["date", "code"]).drop_duplicates(subset=["date", "code"], keep="last")

	# Industry mapping
	if "industry" not in out.columns:
		for col in ["industry_sw", "industry_sw1", "industry_sw2", "industry_sw3"]:
			if col in out.columns:
				out = out.rename(columns={col: "industry"})
				break
	if "industry" not in out.columns:
		raise ValueError("Missing industry column. Require industry or industry_sw.")

	# Factor mapping
	if "PE" not in out.columns and "pe_ttm" in out.columns:
		out = out.rename(columns={"pe_ttm": "PE"})
	if "PB" not in out.columns and "pb_lf" in out.columns:
		out = out.rename(columns={"pb_lf": "PB"})
	if "ROE" not in out.columns and "roe_ttm" in out.columns:
		out = out.rename(columns={"roe_ttm": "ROE"})

	missing_factors = [c for c in ["PE", "PB", "ROE"] if c not in out.columns]
	if missing_factors:
		raise ValueError(f"Missing factor columns: {missing_factors}")

	# Market cap mapping
	if "market_cap" not in out.columns:
		if "mkt_cap_ard" in out.columns:
			out = out.rename(columns={"mkt_cap_ard": "market_cap"})
		elif "val_market_cap" in out.columns:
			out = out.rename(columns={"val_market_cap": "market_cap"})
		else:
			raise ValueError("Missing market_cap source. Need mkt_cap_ard or val_market_cap.")

	# Numeric conversion
	for col in ["PE", "PB", "ROE", "market_cap"]:
		out[col] = pd.to_numeric(out[col], errors="coerce")

	if "close" in out.columns:
		out["close"] = pd.to_numeric(out["close"], errors="coerce")
	else:
		raise ValueError("Missing close column, cannot build y/volatility/momentum safely.")

	out = out.sort_values(["code", "date"]).reset_index(drop=True)

	# Build style controls when absent
	if "volatility" not in out.columns:
		ret = out.groupby("code")["close"].pct_change()
		out["volatility"] = ret.groupby(out["code"]).transform(
			lambda x: x.rolling(20, min_periods=5).std()
		)

	if "momentum" not in out.columns:
		out["momentum"] = out.groupby("code")["close"].pct_change(20)

	# Label y: next-day return (no future leakage to features)
	if "y" not in out.columns:
		out["y"] = out.groupby("code")["close"].shift(-1) / out["close"] - 1

	out = out.replace([np.inf, -np.inf], np.nan)
	needed = [
		"date",
		"code",
		"industry",
		"market_cap",
		"volatility",
		"momentum",
		"PE",
		"PB",
		"ROE",
		"y",
	]
	out = out.dropna(subset=needed)
	out = out.sort_values(["date", "code"]).reset_index(drop=True)
	return out


def save_if_needed(df: pd.DataFrame, name: str) -> None:
	if not SAVE_INTERMEDIATE:
		return
	os.makedirs(INTERMEDIATE_DIR, exist_ok=True)
	path = os.path.join(INTERMEDIATE_DIR, f"{name}.parquet")
	df.to_parquet(path, index=False)
	logging.info("Saved intermediate: %s rows=%s", path, len(df))


def demo_project_structure():
	"""演示项目结构和功能"""
	logging.info("=" * 50)
	logging.info("【量化多因子项目结构演示】")
	logging.info("=" * 50)
	
	# 演示数据处理模块
	logging.info("\n1. 数据处理模块 (data_process):")
	logging.info("   - data_cleaning.py: 数据清洗主流程")
	logging.info("   - neutralize.py: 因子中性化处理")
	logging.info("   - standardize.py: 滚动窗口标准化")
	logging.info("   - outlier_removal.py: 异常值处理")
	
	# 演示因子模块
	logging.info("\n2. 因子模块 (features):")
	logging.info("   - vif_check.py: 滚动窗口VIF检验")
	
	# 演示模型模块
	logging.info("\n3. 模型模块 (model):")
	logging.info("   - rolling_train.py: 滚动岭回归训练")
	
	# 演示回测模块
	logging.info("\n4. 回测模块 (backtest):")
	logging.info("   - factor_backtest.py: 因子回测主逻辑")
	
	# 演示分析模块
	logging.info("\n5. 分析模块 (analysis):")
	logging.info("   - performance_analysis.py: 绩效分析")
	
	logging.info("\n项目特色功能:")
	logging.info("   ✅ 严格未来函数防范")
	logging.info("   ✅ 机构级数据处理标准")
	logging.info("   ✅ 滚动窗口训练与测试")
	logging.info("   ✅ 多维度稳健性检验")
	
	logging.info("\n如需运行完整流程，请准备数据文件:")
	logging.info("   data_raw/market_data.parquet")
	logging.info("   data_raw/financial_ttm.parquet")
	logging.info("   data_raw/industry_data.parquet")
	logging.info("=" * 50)


def run_pipeline() -> None:
	dirs = ensure_output_dirs()

	# 1) 数据读取（可选：重新爬取）
	if RUN_DOWNLOAD:
		logging.info("Step 1/10: data download")
		from data_read.baostock_data_download import main as run_data_download

		run_data_download()
	else:
		logging.info("Step 1/10: skip download and use local raw data")

	# 2) 清洗（直接调用数据清洗逻辑）
	if RUN_CLEANING:
		logging.info("Step 2/10: run cleaning")
		from data_process.data_cleaning import main as run_data_cleaning
		run_data_cleaning()
	else:
		logging.info("Step 2/10: skip cleaning and use local cleaned data")

	try:
		df_clean = load_cleaned_data()
		logging.info("Loaded cleaned rows=%s cols=%s", len(df_clean), len(df_clean.columns))
	except FileNotFoundError:
		logging.info("数据文件不存在，演示项目结构和功能")
		# 演示项目结构而不运行完整流程
		demo_project_structure()
		return

	# extra alignment/dedup/no-leak prep before modeling
	df = prepare_model_data(df_clean)
	save_if_needed(df, "01_prepared")

	# 3) 全风格中性化
	logging.info("Step 3/10: full-style neutralization")
	df = apply_full_neutralization(df)
	save_if_needed(df, "02_neutralized")

	# 4) 滚动标准化
	logging.info("Step 4/10: rolling standardization")
	df = rolling_standardize(df)
	save_if_needed(df, "03_standardized")

	# 5) VIF
	logging.info("Step 5/10: vif check")
	vif_features = ["PE_clean_std", "PB_clean_std", "ROE_clean_std"]
	vif_df = calc_vif(df, vif_features)
	vif_path = os.path.join(dirs["table"], "vif_result.csv")
	vif_df.to_csv(vif_path, index=False, encoding="utf-8-sig")
	logging.info("Saved VIF: %s", vif_path)

	# 6) 滚动训练
	logging.info("Step 6/10: rolling train")
	df_pred = rolling_train(df, train_window=252)
	if df_pred.empty:
		raise RuntimeError("rolling_train returned empty results.")
	save_if_needed(df_pred, "04_pred_all")

	# 7) 纯样本外
	logging.info("Step 7/10: out-of-sample split")
	df_pred_oos = get_out_of_sample_pred(df_pred, test_ratio=0.3)
	if df_pred_oos.empty:
		raise RuntimeError("Out-of-sample prediction set is empty.")
	save_if_needed(df_pred_oos, "05_pred_oos")

	# 8) 分层回测（启用动态滑点）
	logging.info("Step 8/10: decile backtest with dynamic slippage")
	decile_plot = os.path.join(dirs["fig"], "decile_nav.png")
	decile_table = os.path.join(dirs["table"], "decile_performance.csv")
	_, decile_perf_df = factor_decile_backtest(
		df_pred_oos,
		quantile=10,
		cost_rate=0.0003,
		slippage=0.001,
		use_dynamic_slippage=True,
		plot=True,
		save_plot_path=decile_plot,
		save_table_path=decile_table,
	)
	logging.info("Saved decile outputs: %s, %s", decile_plot, decile_table)

	selected = (
		df_pred_oos.groupby("date", group_keys=False)
		.apply(select_top_with_ind_neutral)
		.reset_index(level=0, drop=True)
		.reset_index(drop=True)
	)

	# 应用仓位控制（单票<5%，行业<20%）
	logging.info("应用仓位控制：单票<5%，行业<20%")
	selected_with_weights = weight_control(selected, stock_max_weight=0.05, industry_max_weight=0.2)
	
	nav_plot = os.path.join(dirs["fig"], "institutional_nav.png")
	perf_table = os.path.join(dirs["table"], "institutional_performance.csv")
	nav_net, daily_ret, ann_ret, sharpe, mdd, ic, ic_ir = backtest_institutional(
		selected_with_weights,
		df_pred=df_pred_oos,
		cost_rate=0.0003,
		slippage=0.001,
		use_dynamic_slippage=True,
		plot=True,
		save_plot_path=nav_plot,
		save_table_path=perf_table,
	)

	# 9) 绩效分析
	logging.info("Step 9/10: performance analysis")
	index_ret = df_pred_oos.groupby("date")["y"].mean().sort_index()
	yearly_df, env_df = analyze_performance_by_period(nav_net, daily_ret, index_ret=index_ret)

	yearly_path = os.path.join(dirs["table"], "yearly_performance.csv")
	yearly_df.to_csv(yearly_path, encoding="utf-8-sig")
	if env_df is not None:
		env_path = os.path.join(dirs["table"], "regime_performance.csv")
		env_df.to_csv(env_path, encoding="utf-8-sig")

	decay_path = os.path.join(dirs["table"], "factor_decay.csv")
	decay_df = factor_decay_analysis(df_pred_oos, horizons=(1, 5, 10, 20), save_path=decay_path)

	# 10) 稳健性检验
	logging.info("Step 10/10: robustness checks")
	
	try:
		# 10.1) 分市值组检验
		logging.info("Step 10.1/10: market cap group analysis")
		cap_result = analyze_by_market_cap(df_pred_oos, save_path=os.path.join(dirs["table"], "market_cap_analysis.csv"))
		logging.info(f"分市值组检验完成：{len(cap_result)}组结果")
		
		# 10.2) 分行业有效性检验
		logging.info("Step 10.2/10: industry analysis")
		industry_result = analyze_by_industry(df_pred_oos, save_path=os.path.join(dirs["table"], "industry_analysis.csv"))
		logging.info(f"分行业检验完成：{len(industry_result)}个行业结果")
		
		# 10.3) 参数敏感性检验
		logging.info("Step 10.3/10: parameter sensitivity analysis")
		sensitivity_result = parameter_sensitivity_analysis(df_pred_oos, output_dir=dirs["table"])
		logging.info(f"参数敏感性检验完成：{len(sensitivity_result)}个参数组合")
		
		# 10.4) 原有稳健性检验
		robust_df = run_robustness_tests(df_pred_oos, output_dir=dirs["table"])
		logging.info(f"稳健性检验完成：{len(robust_df)}项检验")
		
	except Exception as e:
		logging.error(f"稳健性检验失败：{e}")
		logging.error(traceback.format_exc())
		# 创建空的DataFrame避免后续错误
		cap_result = pd.DataFrame()
		industry_result = pd.DataFrame()
		sensitivity_result = pd.DataFrame()
		robust_df = pd.DataFrame()

	summary = pd.DataFrame(
		[
			{
				"ann_ret": ann_ret,
				"sharpe": sharpe,
				"mdd": mdd,
				"ic": ic,
				"ic_ir": ic_ir,
				"oos_rows": len(df_pred_oos),
				"decay_rows": len(decay_df),
				"robust_rows": len(robust_df),
				"decile_rows": len(decile_perf_df),
			}
		]
	)
	summary_path = os.path.join(dirs["table"], "pipeline_summary.csv")
	summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

	logging.info("Pipeline finished successfully.")
	logging.info("Final decile figure: %s", decile_plot)
	logging.info("Final institutional figure: %s", nav_plot)
	logging.info("Performance summary: %s", summary_path)


def main() -> None:
	setup_logging()
	try:
		run_pipeline()
	except Exception as exc:
		logging.error("Pipeline failed: %s", exc)
		logging.error(traceback.format_exc())
		raise


if __name__ == "__main__":
	main()
