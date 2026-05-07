# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A-share multi-factor quantitative strategy framework. End-to-end pipeline: data acquisition → cleaning → factor neutralization/standardization → rolling Ridge regression training → decile backtesting → robustness analysis. Targets Chinese A-share market 2010-2024, train/test split at 2018-12-31/2019-01-01.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline (edit RUN_DOWNLOAD/RUN_CLEANING flags in main.py first)
python main.py

# Lint/format
black .
flake8 .
mypy .
```

## Architecture

**10-step sequential pipeline** orchestrated by `main.py:run_pipeline()`:

1. **Data Download** (`data_read/baostock_data_download.py`) — Baostock API (free), produces 5 parquet files: market_data, ipo_delist, st_status, financial_ttm, industry_data. Alternatives: Wind API (`wind_data_download.py`), iFinD MCP (`find_data_download.py`).
2. **Data Cleaning** (`data_process/data_cleaning.py`) — Stock pool filtering, missing value handling, liquidity filtering, outlier removal (MAD), train/test split.
3. **Neutralization** (`data_process/neutralize.py`) — Per-date Ridge regression residuals removing market cap, volatility, momentum, industry effects from PE/PB/ROE.
4. **Standardization** (`data_process/standardize.py`) — 252-day rolling StandardScaler, minimum 60 days history.
5. **VIF Check** (`features/vif_check.py`) — Collinearity check on standardized factors.
6. **Rolling Training** (`model/rolling_train.py`) — 252-day rolling Ridge regression, predicts next-day return.
7. **OOS Split** (`model/rolling_train.py:get_out_of_sample_pred`) — Last 30% of dates as pure out-of-sample.
8. **Decile Backtest** (`backtest/factor_backtest.py`) — Industry-neutral decile sorting, dynamic slippage model, position constraints (5% single stock, 20% industry).
9. **Performance Analysis** (`analysis/performance_analysis.py`) — Yearly, regime, market-cap, industry, factor decay analysis.
10. **Robustness Tests** (`analysis/performance_analysis.py`) — Parameter/cost/quantile sensitivity, market cap groups.

## Configuration

All pipeline parameters in `config.py`. Runtime switches in `main.py`:
- `RUN_DOWNLOAD` — Enable Baostock data download
- `RUN_CLEANING` — Enable data cleaning step
- `SAVE_INTERMEDIATE` — Save intermediate parquet files to `intermediate/`

## Anti-Future-Function Rules

Critical design constraint — never use future information:
- Factor calculations use data up to t-1 only
- Financial data aligned with T+2 trading day delay
- Rolling standardization uses only historical data (date < current date)
- Rolling training uses strict temporal cutoffs
- Forward-fill only for missing values (never backward-fill)

## Data Format

All data is parquet files. Pipeline intermediate outputs: `01_prepared.parquet`, `02_neutralized.parquet`, etc. in `intermediate/`. No database — file-based throughout.

## Known Issues

- `data_process/data_cleaning.py` uses relative paths (`../data_raw`) that assume running from a subdirectory, conflicting with `main.py` running from project root
- Data directories are empty by default — must set `RUN_DOWNLOAD = True` or place parquet files manually
- No test suite exists despite pytest being in requirements
- Placeholder files exist: `clean_market_data.py`, `clean_financial_data.py`, `single_factor_backtest.py`, `multi_factor_backtest.py`
