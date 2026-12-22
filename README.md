# Multi-Modal Hybrid Deep Learning for Robust Multi-Day Stock Direction Forecasting

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Conference](https://img.shields.io/badge/Conference-IC--AIMLC%202026-brightgreen.svg)](#research-paper)

An institutional-grade quantitative equity research and algorithmic forecasting platform developed for the **National Stock Exchange of India (NSE)**. This repository hosts both the complete end-to-end production software stack (data ingestion, feature engineering, neural training, portfolio execution, and interactive analytics dashboard) and the research paper manuscript submitted to **IC-AIMLC 2026** (IEEE Conference on Artificial Intelligence, Machine Learning & Cybernetics).

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Key Empirical Results](#key-empirical-results)
- [Research Paper & Deliverables](#research-paper--deliverables)
- [Repository Structure](#repository-structure)
- [Installation & Quickstart](#installation--quickstart)
- [Interactive Analytics Dashboard](#interactive-analytics-dashboard)
- [Reproducing Research Experiments](#reproducing-research-experiments)
- [Anti-Leakage & Embargo Protocol](#anti-leakage--embargo-protocol)
- [Trading Strategy & Execution Rules](#trading-strategy--execution-rules)
- [Citation](#citation)
- [License](#license)

---

## System Architecture

```
                                 [ Raw Market Data ]
             +----------------------------+----------------------------+
             |                                                         |
   NSE 16-Year OHLCV Data                                    Pre-Trade Financial News
(RELIANCE, TCS, HDFCBANK, ITC, SUNPHARMA)               (Google News RSS, MoneyControl, ET)
             |                                                         |
             v                                                         v
   Temporal Feature Pipeline                                 Tabular & Sentiment Pipeline
 (20-Day Lookback Sequence X_seq)                          (Cross-Sectional Vector x_tab)
• Normalized OHLCV price returns                         • Market-regime features (NIFTY 50)
• RSI-14, MACD, Bollinger Bands                          • 6 Candlestick edge pattern flags
• ATR-14, Volume Ratio, EMA distance                     • Relative strength & Loughran-McDonald lexicon
             |                                                         |
             v                                                         v
   [ Branch 1: Temporal Encoder ]                            [ Branch 2: Tabular Encoder ]
  2-Layer Bidirectional GRU (H=48)                           Dense MLP Projection (dim=32)
  + 4-Head Multi-Head Self-Attention                         GELU Activation + LayerNorm + Dropout
             |                                                         |
             +----------------------------+----------------------------+
                                          |
                                          v
                           [ Multimodal Late Fusion Core ]
                         Concatenation [e_seq || e_tab] (dim=80)
                         Dense Projection Block (dim=64, GELU)
                                          |
                      +-------------------+-------------------+
                      |                                       |
                      v                                       v
          [ Continuous Return Head ]             [ Directional Signal Head ]
          5-Day Forward Return (y_ret)             Binary Direction (p_dir)
             MSE Loss Optimization                   BCE Loss Optimization
```

---

## Key Empirical Results

All metrics are audited across 16 calendar years (2010–2025) of daily cash market trading bars under a strict $\ge 5$-day post-training embargo buffer.

### 1. Main 7-Architecture Benchmark (Averaged Over 5 NSE Equities)

| Architecture | Model Family | Directional Acc. | Trade Win Rate | Total Return | Sharpe Ratio | Max Drawdown |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Transformer** | Individual (Self-Attn) | 48.04% | 52.80% | +11.06% | **0.732** | 22.32% |
| **Multi-Input Hybrid** | Proposed (BiGRU + MLP) | 51.14% | **54.22%** | **+11.20%** | 0.452 | 20.42% |
| **CNN + LSTM** | Hybrid (1D-Conv + LSTM) | 50.42% | 51.72% | +8.90% | 0.408 | 21.04% |
| **GRU** | Individual (Gated Recurr) | 49.98% | 51.32% | +5.22% | 0.360 | **19.60%** |
| **LSTM** | Individual (Recurrent) | 50.42% | 48.86% | +6.10% | 0.330 | 22.22% |
| **LSTM + Transformer** | Hybrid (Recurr + Attn) | **51.36%** | 51.32% | +4.64% | 0.248 | 20.26% |
| **GRU + Transformer** | Hybrid (Gated + Attn) | 48.04% | 48.08% | -5.22% | -0.140 | 26.72% |

### 2. 5-Stage Feature Ablation Study

| Stage | Feature Configuration | Architecture | Directional Acc. | Total Return | Sharpe Ratio | Win Rate |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **EXP-1** | Basic Market (OHLCV) | Standard LSTM | 49.83% | +1.03% | 0.10 | 49.53% |
| **EXP-2** | Market + Technical Indicators | Standard LSTM | 50.57% | -10.27% | -0.19 | 46.63% |
| **EXP-3** | Market + News Sentiment | Standard LSTM | 51.40% | -2.70% | 0.06 | 50.43% |
| **EXP-4** | **Hybrid (Technicals Only)** | **Hybrid Late Fusion** | **53.47%** | **+13.27%** | **0.44** | **52.97%** |
| **EXP-5** | Full Hybrid (With News) | Full Hybrid System | 52.93% | +7.40% | 0.27 | 51.23% |

### 3. Combined Robustness Matrix (Transaction Friction & Benchmark Regimes)

| Test Dimension / Level | Directional Acc. | Net Total Return | Sharpe Ratio | Trade Win Rate |
| :--- | :---: | :---: | :---: | :---: |
| **0.05% Fee (Institutional Execution)** | 51.14% | **+19.28%** | **1.43** | 57.81% |
| **0.10% Fee (Standard Cash Delivery)** | 51.14% | **+18.22%** | **1.37** | 57.27% |
| **0.20% Fee (Conservative Turnover Drag)** | 51.14% | +16.15% | 1.24 | 56.62% |
| **Bull Market Regime** | 52.70% | +32.40% | 1.12 | 62.10% |
| **Bear Market Regime (-6% Stop-Loss)** | 52.50% | -6.40% | -0.18 | 47.90% |
| **Sideways Consolidation** | 47.20% | +8.20% | 0.31 | 52.40% |

---

## Research Paper & Deliverables

The accompanying research paper strictly adheres to the official **IEEE Conference Two-Column Format** and satisfies the strict 6-page limit for IC-AIMLC 2026:

- **Submission PDF (5 Pages, IEEE Two-Column)**: [`IC_AIMLC_FINAL_CORRECTED_IEEE.pdf`](IC_AIMLC_FINAL_CORRECTED_IEEE.pdf)
- **Editable Source Manuscript (.docx)**: [`IC_AIMLC_FINAL_CORRECTED_IEEE.docx`](IC_AIMLC_FINAL_CORRECTED_IEEE.docx)
- **Synchronized Markdown Manuscript**: [`research/paper/manuscript.md`](research/paper/manuscript.md)
- **High-Resolution Figures (300 DPI)**: [`research/paper/figures/`](research/paper/figures/)
- **Audited Empirical Data Tables**: [`research/tables/`](research/tables/)

---

## Repository Structure

```
├── IC_AIMLC_FINAL_CORRECTED_IEEE.docx  # Final IEEE conference paper (.docx)
├── IC_AIMLC_FINAL_CORRECTED_IEEE.pdf   # Final IEEE conference paper (.pdf, 5 pages)
├── requirements.txt                    # Project dependencies
├── run_server.py                       # Launch FastAPI backend & dashboard
├── run_pipeline.py                     # Master execution pipeline
├── daily_scanner.py                    # Daily market scanner & signal generator
├── download_universe.py                # Automated NSE data downloader
├── data/
│   ├── raw/                            # 16-year daily OHLCV CSVs (2010–2025)
│   ├── processed/                      # Preprocessed feature cache
│   └── portfolio.json                  # Simulated portfolio state
├── research/
│   ├── paper/
│   │   ├── figures/                    # Publication figures (300 DPI)
│   │   ├── manuscript.md               # Synchronized markdown paper source
│   │   └── references.bib              # BibTeX literature citations
│   ├── tables/                         # Audited CSV experimental results
│   └── scripts/
│       ├── build_ieee_manuscript.py    # Master IEEE DOCX & PDF builder
│       ├── generate_corrected_figures.py # 300 DPI figure generator
│       └── run_research_experiments.py # Master empirical experiment runner
├── src/
│   ├── data/                           # Data loading, cleaning & RSS news fetcher
│   ├── features/                       # Technical indicators, market regimes, relative strength
│   ├── edges/                          # Deterministic candlestick edge detectors
│   ├── models/                         # PyTorch architectures (LSTM, GRU, Transformer, Hybrid)
│   ├── portfolio/                      # Execution engine, position sizing & metrics
│   └── dashboard/                      # FastAPI API server & web static assets
└── tests/                              # Comprehensive test suite
```

---

## Installation & Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Set Up Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Interactive Dashboard
```bash
python run_server.py
```
Open your browser at `http://127.0.0.1:8000` to access the quantitative research platform.

### 5. Refresh NSE EOD Market Data (Optional)
Local CSV histories span `2010-01-05` to `2025-12-30`. To incrementally append newer NSE Bhavcopy sessions and refresh checkpoints:
```bash
python download_universe.py --refresh-core
python scripts/precompute_models.py
```
When local data is behind today's date, `GET /api/health` and the dashboard automatically surface `STALE_EOD_ARCHIVE` and label forecasts as `HISTORICAL_ARCHIVE_SIMULATION`.

### 6. Automated Test Verification
```bash
python tests/test_leakage.py
python tests/test_portfolio.py
python tests/test_api_endpoints.py
python tests/test_fast_integration.py
python tests/test_comprehensive_audit.py
# Or using pytest (after pip install -r requirements.txt):
pytest tests/
```

---

## Cloud Deployment (Docker & Render / Railway)

> **PAPER / SIMULATION ONLY — NOT FINANCIAL ADVICE**: QuantDesk is hard-locked to `EXECUTION_MODE = "SIMULATION_ONLY"` (`ALLOW_LIVE_TRADING = False` in `src/safety.py`). Automated real-money order execution is permanently disabled (`POST /api/execute-order` returns HTTP `403`).

### Docker (Linux CPU Runtime)
```bash
docker build -t stockpred-quantdesk .
docker run -p 8000:8000 -e PORT=8000 stockpred-quantdesk
# Healthcheck endpoint: GET http://127.0.0.1:8000/api/health
```

### Render / Railway (`Procfile`)
The included `Procfile` starts Uvicorn cleanly on `${PORT}`:
```text
web: uvicorn src.dashboard.api:app --host 0.0.0.0 --port ${PORT:-8000}
```
Set `ALLOWED_ORIGINS` (comma-separated URLs) in your cloud environment variables for strict production CORS configuration.

---

## High-Performance Low-Latency Inference

QuantDesk employs an optimized inference architecture reducing end-to-end prediction latency from **~47.5 seconds to <80 milliseconds (~664× speedup)**:

- **Persistent Model Checkpoints**: PyTorch state dicts and normalization statistics are persisted to `data/models/{SYMBOL}_hybrid.pt`.
- **In-Memory Model Warmup**: PyTorch models are pre-warmed and retained in memory with thread-safe access (`_MODEL_LOCK`), eliminating per-request weights loading.
- **Persistent Benchmark Caching**: Out-of-sample benchmark metrics across all 7 deep learning architectures are cached to `data/benchmark_cache/{SYMBOL}_{ratio}.json`.
- **Content-Based Feature Caching**: Extracted market indicators are cached by content hash (`last_close`, `len`, `date`), reducing feature preparation to ~6ms.
- **Inference Mode**: Fully compiled forward passes using `torch.inference_mode()` with zero autograd tracking overhead.
- **Network Resilience**: Strict timeouts on news RSS feeds with graceful fallback to cached sentiment, preventing network I/O hangs.

| Component | Unoptimized (Per-Request Training) | Optimized (In-Memory + Checkpoint) | Speedup |
| :--- | :---: | :---: | :---: |
| Full 7-Model Training | 47,500 ms | **0 ms** (Persistent Cache) | Instant |
| Feature Extraction & Sentiment | 1,260 ms | **6.6 ms** (Content Cache) | 190× |
| Model Weight Loading | N/A (Retrained) | **0.01 ms** (In-Memory Cache) | Instant |
| PyTorch Forward Pass | ~50 ms | **6.3 ms** (`inference_mode`) | ~8× |
| **End-to-End Prediction** | **~48,800 ms** | **~25 – 80 ms** | **>600×** |

---

## Reliability, Risk Management & Safety Readiness

- **Safety Lock (`src/safety.py`)**: Hard-locked to `EXECUTION_MODE = "SIMULATION_ONLY"` (`ALLOW_LIVE_TRADING = False`). Any live order attempt (`POST /api/execute-order`) is blocked with HTTP 403.
- **Data Freshness Monitoring (`GET /api/health`)**: Inspects latest EOD bar dates and flags stale local archives before paper-trading decisions.
- **Portfolio Exposure & Sizing (`src/portfolio/engine.py`)**: Inverse-volatility weighted sizing with single-stock cap (`<= 40%`), sector cap (`<= 55%`), ATR-calibrated stop-loss (`4%–8%`), regime-aware cash reserve (`25%` bearish), and `NIFTY 50` benchmark comparison.
- **Calibration & Multi-Seed Audit (`src/models/reliability.py` & `GET /api/reliability-audit`)**: Computes Brier score, Expected Calibration Error (ECE), validation-split temperature scaling, multi-seed variance, and classical baselines (Ridge/LogReg, Random Forest, Majority Persistence, EMA rule).
- **Full Audit Report**: See [PROJECT_RELIABILITY_AUDIT_REPORT.md](PROJECT_RELIABILITY_AUDIT_REPORT.md) for verified findings and protocol reconciliations.

---

## Interactive Analytics Dashboard

The platform includes a modern dark-themed web dashboard with 8 specialized analytical tabs:
1. **Overview**: Portfolio equity curves, CAGR, Sharpe ratio, Sortino ratio, max drawdown, and allocation.
2. **Stock Screener**: Multi-asset cross-sectional screener with directional predictions, probability scores, and edge rankings.
3. **Stock Details**: Interactive candlestick price charts, volume overlays, technical indicators (RSI, MACD), and detected pattern flags.
4. **Edge Lab**: Statistical evaluation of discovered candlestick patterns, win rates, and edge scores.
5. **Model Lab**: Cross-architecture comparison matrix, feature importance attributions, and training loss trajectories.
6. **Backtest Lab**: Interactive parameter grid configuration (holding days, threshold, capital, transaction fees).
7. **Robustness**: Stress testing across market regimes (Bull, Bear, Sideways) and fee sensitivity curves.
8. **NSE Data Manager**: Asset universe coverage, data download status, and automated synchronization.

---

## Reproducing Research Experiments

To re-run the empirical evaluations and regenerate all paper tables and publication figures:

```bash
# 1. Run all 6 systematic experiments (generates research/tables/*.csv)
python research/scripts/run_research_experiments.py

# 2. Regenerate high-resolution 300 DPI figures
python research/scripts/generate_corrected_figures.py

# 3. Compile the submission-ready IEEE PDF and DOCX (strictly <= 6 pages)
python research/scripts/build_ieee_manuscript.py
```

---

## Anti-Leakage & Embargo Protocol

To prevent lookahead label leakage across multi-day forecast horizons ($h = 5$), the evaluation protocol implements a rigorous split:
- Chronological train/test split: $N_{\text{split}} = \lfloor 0.80 \cdot N \rfloor$.
- **Purging & Embargo Buffer**: Observations from index $N_{\text{split}} - 5$ to $N_{\text{split}} - 1$ are completely removed from the training set.
- This guarantees $t_{\text{train,max}} + 5 \le t_{\text{test,min}}$, preventing overlapping target label intervals from leaking into the out-of-sample evaluation period.
- Feature standardization parameters ($\mu_{\text{train}}, \sigma_{\text{train}}$) are computed exclusively on the training partition.

---

## Trading Strategy & Execution Rules

The simulated backtesting engine executes under realistic market constraints:
- **Strategy Type**: Long-only cash equity portfolio.
- **Position Sizing**: Allocates 95% of available capital per trade, maintaining a 5% cash reserve buffer.
- **Signal Execution**: Model emits an out-of-sample directional probability $p_t^{\text{dir}}$ at close of day $t$. If $p_t^{\text{dir}} \ge 0.50$, a long position is initiated at next session's Open with 0.05% slippage ($P_{\text{exec}} = P_{t+1}^{\text{open}} \times 1.0005$).
- **Deterministic Exit Conditions**: Positions exit at next session's Open with 0.05% slippage upon the earliest of:
  1. Fixed stop-loss: Unrealized return $\le -6.0\%$.
  2. Fixed profit target: Unrealized return $\ge +12.0\%$.
  3. Time-based horizon: 15 trading days elapsed.
- Fixed ex-ante without test-set tuning.

---

## Citation

If you find this research or codebase useful in your work, please cite:

```bibtex
@inproceedings{hybrid_stock_forecasting_2026,
  title     = {Multi-Modal Hybrid Deep Learning for Robust Multi-Day Stock Direction Forecasting},
  author    = {Quantitative Systems and Machine Learning Research Group},
  booktitle = {Proceedings of the International Conference on Artificial Intelligence, Machine Learning & Cybernetics (IC-AIMLC)},
  year      = {2026},
  publisher = {IEEE},
  address   = {Bhopal, India}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
