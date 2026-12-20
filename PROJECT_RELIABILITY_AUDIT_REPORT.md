# Complete Project Reliability Audit & Deployment Readiness Report

**Project:** Multi-Modal Hybrid Deep Learning for Robust Multi-Day Stock Direction Forecasting (**QuantDesk**)  
**Repository:** `https://github.com/krushna881/Stock_Marke_Prediction_using_hybrid_DL_Framworks`  
**Audit Date:** December 18, 2026  
**Audit Principle:** Evidence strictly verified from repository source files, checkpoints, CSV result tables, and direct code execution. Zero fabricated metrics.

---

## 1. Executive Summary & Git Working-Tree Status

The repository implements an end-to-end NSE cash-market quantitative research pipeline (2010-01-05 to 2025-12-30 daily EOD bars for `RELIANCE`, `TCS`, `HDFCBANK`, `ITC`, `SUNPHARMA`, and benchmark `^NSEI`), a 7-model PyTorch benchmarking framework, anti-leakage time-series splitting, and a FastAPI + Chart.js dashboard (`QuantDesk`).

Before beginning improvements, the baseline audit identified **6 Critical/High-severity engineering and quantitative issues** plus **uncommitted working-tree deletions** that must be tracked carefully:

| Severity | Area | Finding (Verified from Code/Data) |
| :--- | :--- | :--- |
| **CRITICAL** | Backtest Simulation (`src/dashboard/api.py:453-539`) | `/api/backtest` simulates trades over `benchmark_res['curve_data']`, which `benchmark_suite.py:643` downsamples (`stride = max(1, len(test_dates)//80)`, ~10 trading days per step). Counting `days_held += 1` per strided point makes `holding_days=15` span ~150 trading days and inflates daily Sharpe (`* sqrt(252)`) on ~10-day returns. |
| **CRITICAL** | Synthetic Sentiment Metrics (`src/models/benchmark_suite.py:607-616`) | When `has_sentiment_cols` is False (such as in `research/scripts/run_research_experiments.py` Experiment 3), `run_full_benchmark` emits hardcoded offsets (`+1.2%` Acc, `+1.5%` DirAcc, `+2.4%` Return, `+0.12` Sharpe) rather than evaluating a real model, explaining why all 5 rows in `research/tables/news_sentiment_results.csv` have identical deltas. |
| **CRITICAL** | Sentiment Temporal Broadcast (`src/features/pipeline.py:49-55`) | When `include_sentiment=True`, `FeaturePipeline.run()` assigns today's scalar live news sentiment (`build_sentiment_features(sym)`) identically to all ~3,900 historical rows (2010–2025). This creates zero-variance historical columns and potential future-to-past temporal leakage if used in historical training. |
| **HIGH** | Model Selection vs. Inference Mismatch (`src/dashboard/api.py:372-385`, `model_manager.py`) | Only the `"hybrid"` checkpoint is persisted in `data/models/`. Selecting `LSTM`, `GRU`, `Transformer`, `LSTM + Transformer`, `GRU + Transformer`, or `CNN + LSTM` in `/api/stock-prediction` does not execute live PyTorch inference for that architecture; instead it displays historical backtest `total_return_%` in the 5-day `expected_return_%` field. |
| **HIGH** | Untrained Uncertainty Head (`src/models/benchmark_suite.py:413`) | `HybridModel.head_var` (`Softplus`) is never included in the training loss (`train_torch_model` discards `_ = p_var`), so live variance outputs reflect random initialization rather than calibrated aleatoric uncertainty. |
| **HIGH** | Error Masking & Silent Fallbacks (`src/dashboard/api.py:314, 557-558`) | `run_backtest` catches exceptions (`traceback.print_exc()`) with no `return` statement, returning HTTP 200 `null`. Invalid symbols across 5 endpoints silently overwrite `symbol = "RELIANCE"` instead of returning HTTP 404. |
| **HIGH** | Regime Leakage & Missing Fields in Stress Test (`src/models/robustness.py:55, 70-89`) | `regime_sensitivity` splits the test set by future 5-day target return (`y_ret_test > 0.01`) instead of causal market regime (`Mkt_Bull`). `cost_sensitivity` omits `directional_accuracy_%` and `max_drawdown_%` (showing `0.0` in `robustness_results.csv`). |
| **MEDIUM** | Scaler Boundary & Embargo (`src/models/benchmark_suite.py:260-298`) | Feature normalization (`seq_mean`, `tab_mean`) is computed over `df[:int(len(df)*train_ratio)]`, which includes the 5 embargo rows immediately preceding `train_size` rather than strictly stopping at `train_end`. |
| **MEDIUM** | Duplicate Code & Architecture Drift | Two divergent hybrid classes exist (`src/models/hybrid_model.py:HybridQuantModel` unused by API vs. `src/models/benchmark_suite.py:HybridModel`), two `ExperimentTracker` classes (`src/experiments/tracker.py` SQLite vs. `src/models/experiment_tracker.py` JSON), and two scanners (`daily_scanner.py` vs. `src/scanner.py` which uses technical rules rather than the PyTorch model). |
| **MEDIUM** | Portfolio Risk & Benchmark Gaps (`src/portfolio/engine.py:176-303`) | `create_portfolio` assigns naive `1/N` weights with zero single-stock cap, zero sector concentration cap, zero volatility parity sizing (ignoring `src/backtest/sizing.py`), and `backtest_portfolio` deducts a flat `0.001 / 252` daily fee instead of turnover costs while benchmarking against asset 0 instead of `^NSEI`. |
| **MEDIUM** | Missing Calibration, Multi-Seed & Readiness Guards | No Brier score / ECE probability calibration checks, single global seed `42` without per-model reset or multi-seed variance evaluation, no `/api/health` data freshness check (data ends `2025-12-30` vs. current date `2026-12-18`), and no explicit `SIMULATION_ONLY` paper-trading safety guard. |

### Uncommitted Git Working-Tree Observations (`git status`)
- Prior workspace cleanup left unstaged deletions of `IC_AIMLC_FINAL_CORRECTED_IEEE_REVISED.pdf`, `research/paper/IC_AIMLC_FINAL_CORRECTED_IEEE.*`, `research/paper/manuscript.docx`, and `research/scripts/*.py`. Those files remain preserved in Git commit `HEAD` (`cb5348f`) and were **not** modified or removed during this audit.
- `README.md`, `src/dashboard/api.py`, `src/dashboard/static/app.js`, `src/data/news_fetcher.py`, `src/features/pipeline.py`, `src/models/benchmark_suite.py`, `src/models/model_manager.py`, `scripts/precompute_models.py`, `data/models/*.pt`, and `data/benchmark_cache/*.json` contain the recent latency optimization work (reducing prediction latency from ~47.5s to ~20–80ms).

---

## 2. Detailed Code Audit

### 2.1 Data Loading, Cleaning & Features
- **`src/data/loader.py`**: Resolves CSVs cleanly across `data/processed/` and `data/raw/` (selecting largest file by byte size), parses dates, sorts ascending, and calls `clean_ohlcv()`. Core dataset spans **2010-01-05 to 2025-12-30** (`3,947` rows for equities; `3,927` rows for `^NSEI`).
  - *Issue*: `get_data_summary()` hardcodes `'start_date': '2024-01-05', 'end_date': '2024-06-14', 'avg_volume': 150000` for non-core universe stocks (lines 109-111).
- **`src/data/cleaner.py`**: Enforces OHLC bounds, forward-fills up to 3 days, removes >50% single-day jumps, calculates VWAP, candlestick shadow geometry, and returns. Clean overall, though `ffill(limit=3)` on gaps is safe and standard.
- **`src/features/technical.py`**: Pure backward-looking rolling/EWMA indicators (`RSI_14`, `MACD`, `Stoch_K/D`, `EMA_9/21/50/200`, `ATR_14`, `BB_Upper/Lower/Width/PctB`, `Vol_21d`, `Vol_Ratio`, `OBV`). Zero lookahead leakage.
- **`src/features/regimes.py`**: Uses causal `ewm(span=200)` and `rolling(252).quantile(...)`. Triggers Pandas `FutureWarning` on `.pct_change()` default `fill_method='pad'`.
- **`src/edges/patterns.py`**: Causal pattern flags (`P_MomBreakout`, `P_RSI_Reversion`, `P_BBSqueeze`, `P_BullEngulfing`, `P_GoldenCross`, `P_RS_Leader`). Clean, zero lookahead.
- **`src/features/pipeline.py`**:
  - `_FEATURE_CACHE` safely caches technical + pattern + regime features keyed on `(sym, len, last_close, last_date, include_sentiment)`.
  - *Bug*: When `include_sentiment=True`, lines 49-55 fetch live news once and assign scalar constants across the entire 15-year historical DataFrame.

### 2.2 Models, Training & Inference Consistency
- **Implemented `HybridModel` (`src/models/benchmark_suite.py:170-221`)**:
  - Sequence branch: 2-layer Bidirectional GRU (`hidden_dim=44` in benchmark / `40` in walk-forward & robustness, default `48`), linear additive temporal attention (`nn.Linear(hidden_dim * 2, 1)` + `F.softmax(..., dim=1)`). Note: **single-head additive temporal attention**, not multi-head self-attention (code comment/docs sometimes call it "Transformer Attention", which is slightly imprecise for `HybridModel` although `PureTransformer` / `LSTM_Transformer` / `GRU_Transformer` do use `nn.TransformerEncoderLayer` multi-head self-attention).
  - Tabular branch: `Linear(tab_features, H) -> LayerNorm -> GELU -> Dropout(0.15) -> Linear(H, H)`.
  - Late Fusion: `cat([seq_emb (2H), tab_emb (H)]) -> Linear(3H, H) -> LayerNorm -> GELU -> Dropout(0.15)`.
  - Heads: `head_ret` (HuberLoss), `head_dir` (`BCEWithLogitsLoss`, weighted `0.5 * l_dir`), `head_var` (`Softplus`, **not trained**).
- **Training vs. Inference Discrepancy**:
  - `run_full_benchmark` hardcodes `include_sentiment=False` at line 440 even when called with `include_sentiment=True`.
  - `prepare_benchmark_dataset()` creates `seq_cols` (6 features: `['Return', 'RSI_14', 'Vol_Ratio', 'BB_PctB', 'Dist_EMA_21', 'ATR_14']`) and `tab_cols` (11 technical/regime factors + 6 `P_*` patterns = 17 features when `include_sentiment=False`), NOT 18 sequential + 14 tabular features mentioned in older prose. Note: Checkpoint metadata (`seq_cols`, `tab_cols`) preserves exact runtime consistency between `HybridModel` training and `run_fast_inference`.
  - `model_manager.py` only caches `"hybrid"` weights. Requesting any of the other 6 models on `/api/stock-prediction` falls back to returning `model_metrics['total_return_%']` as `expected_return_%`.
- **Single-Seed Order Dependence**:
  - `torch.manual_seed(42)` runs once at module import (`benchmark_suite.py:30-31`). Model metrics vary slightly depending on execution order and have never been tested across multiple random seeds.

### 2.3 Backtesting, Risk Management & Portfolio Engine
- **`src/backtest/engine.py` & `costs.py` & `sizing.py`**:
  - `costs.py` accurately models Zerodha-style NSE cash delivery costs (STT 0.1% both sides, NSE txn 0.00325%, GST 18% on brokerage+txn, SEBI 0.0001%, Stamp duty 0.015% buy side) + basis-point slippage.
  - *Bug*: `engine.py:65` measures holding period in **calendar days** `(date - pos['entry_date']).days >= hold_days` rather than trading sessions, and `_close_position` fills at `Close` while `_open_position` fills at `Open`.
  - `sizing.py` implements `size_volatility_parity()` using ATR, but it is unused by both `BacktestEngine` and `PortfolioEngine`.
- **`src/portfolio/engine.py`**:
  - `analyze_stock_metrics()` uses heuristic technical rules (`bullish_factors >= 4`), NOT the trained PyTorch model.
  - `create_portfolio()` has no position cap, no sector diversification cap, no market-regime cash buffer scaling, and `backtest_portfolio()` uses naive daily `0.001 / 252` cost drag.
- **`src/dashboard/api.py` `/api/backtest`**:
  - Runs simulation over strided `curve_data` (~80 points across ~780 test days, stride ≈ 9–10 days), corrupting holding-period logic and inflating Sharpe ratios.

### 2.4 Reconciling Reported Research Metrics (Verified from `research/tables/*.csv`)
An audit of the repository's saved CSV tables explains the exact mathematical source of every number and resolves apparent discrepancies:

1. **Table II (`model_comparison_aggregate.csv`, 5 NSE equities)**:
   - `Multi-Input Hybrid`: Directional Accuracy = `51.14%`, Binary Accuracy = `50.72%`, Win Rate = `54.22%`, Total Return = `+11.20%`, Sharpe = `0.452`, Max Drawdown = `20.42%`.
   - *Protocol*: Non-overlapping 5-day trades (`compute_model_metrics`, `i += 5`, `transaction_cost = 0.001` roundtrip `0.20%`, no stop-loss/take-profit).
2. **Table IV / README Friction Matrix (`backtest_results.csv`, 135-config grid)**:
   - `0.05%` fee mean across 45 runs: Net Return = `+19.28%`, Sharpe = `1.426` (`1.43`), Win Rate = `57.81%`.
   - `0.10%` fee mean across 45 runs: Net Return = `+18.22%`, Sharpe = `1.366` (`1.37`), Win Rate = `57.27%`.
   - `0.20%` fee mean across 45 runs: Net Return = `+16.15%`, Sharpe = `1.245` (`1.24`), Win Rate = `56.62%`.
   - *Protocol*: Generated via the `/api/backtest` simulator (trailing 15/10/5 step settings with -6% SL / +12% TP on `curve_data`). **Not directly comparable** to Table II due to (a) stop-loss/take-profit asymmetry, (b) variable thresholds `[0.45, 0.50, 0.55]` and holding steps `[5, 10, 15]`, and (c) the strided-curve bug inflating Sharpe.
3. **Audit Document Discrepancy (`research/final_research_audit.md`)**:
   - `final_research_audit.md` cites `+40.3%` (`0.84` Sharpe) at 0.05% and `+25.3%` (`0.59` Sharpe) at 0.10%, which matches an earlier un-strided/different run and contradicts `research/tables/backtest_results.csv`.
4. **Ablation (`ablation_summary.csv`, 3 equities: RELIANCE, TCS, HDFCBANK)**:
   - `EXP-1` (`49.83%`, `+1.03%`), `EXP-2` (`50.57%`, `-10.27%`), `EXP-3` (`51.40%`, `-2.70%`), `EXP-4` (`53.47%`, `+13.27%`), `EXP-5` (`52.93%`, `+7.40%`). Return jump from EXP-2 (`-10.27%`) to EXP-4 (`+13.27%`) is indeed `+23.54%` (`Sharpe +0.63` from `-0.193` to `+0.443`).
5. **Walk-Forward (`walk_forward_results.csv`, 9 folds = 3 equities × 3 chronological windows)**:
   - Mean Directional Accuracy = `51.76%`, Sample SD (`ddof=1`) = `3.98%` (Population SD = `3.75%`), Mean Sharpe = `0.279`, Mean Period Return = `+11.41%`. (Note: `final_research_audit.md` mentions `4.1%` SD and `92.0/100` score.)
6. **News Sentiment (`news_sentiment_results.csv`)**:
   - All 5 symbols show identical `+1.5%` accuracy, `+2.4%` return, `+0.12` Sharpe due to the hardcoded fallback block in `benchmark_suite.py:607-616`. Must be explicitly disclosed as an artifact of missing historical time-aligned news, not an empirical measurement.

---

## 3. Staged Remediation Plan

Improvements will be executed in **4 small, independently verified stages**, keeping all core research paths intact:

1. **Stage 1 — Core Bug Fixes & Leakage Hardening**:
   - Fix scaler embargo boundary in `benchmark_suite.py`; remove fabricated sentiment fallback offset; prevent historical scalar news broadcast leakage in `pipeline.py` (allow live point inference sentiment separately); fix `robustness.py` causal regime segmentation & threshold-aware metrics; fix `regimes.py` `FutureWarning`; fix `backtest/engine.py` trading-day count; fix `api.py` `/api/backtest` full-series simulation, missing 500 return, and strict symbol validation (HTTP 404).
   - Extend `model_manager.py` to support saving/loading **all 7 benchmarked architectures** so model selection runs genuine forward passes.
2. **Stage 2 — Model Reliability, Calibration & Multi-Seed Suite**:
   - Add `src/models/reliability.py`: probability calibration (Brier Score, Expected Calibration Error, reliability diagram bins, temperature scaling check), classical baseline comparison (`LogisticRegression`, `Ridge`, `RandomForest`, `Majority-Class`), and multi-seed evaluation (`mean ± std` across seeds) + multi-stock walk-forward runner.
3. **Stage 3 — Portfolio Risk Management**:
   - Upgrade `src/portfolio/engine.py` with ATR/volatility-adjusted position sizing, max single-stock exposure cap (`<= 35%`), sector concentration cap (`<= 50%`), bear-regime cash reserve scaling, turnover-based delivery costs, `^NSEI` benchmark comparison, and Bull/Bear/Sideways breakdown.
4. **Stage 4 — Deployment Readiness, Safety Guards & Automated Tests**:
   - Add `src/safety.py` (`EXECUTION_MODE = "SIMULATION_ONLY"` guard blocking any live order dispatch), `/api/health` endpoint with EOD data freshness checks, `GZipMiddleware`, structured logging, Pydantic range validation, frontend error banners/timeouts in `app.js` + paper-trading badge in `index.html`, and comprehensive `tests/test_comprehensive_audit.py`.
