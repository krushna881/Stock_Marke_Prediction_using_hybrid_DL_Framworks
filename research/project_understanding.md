# System Architecture & Technical Specification
## Project: Stock Price Prediction Using an Advanced Hybrid Deep Learning Framework

This document provides a comprehensive, verified technical description of the implemented stock prediction and quantitative research system. All details reflect the actual codebase.

---

## 1. System Overview

The application is an end-to-end quantitative financial analysis and predictive modeling platform for National Stock Exchange of India (NSE) cash equities. The platform ingests daily adjusted End-of-Day (EOD) market bhavcopy data, extracts technical factors, performs market regime classification, identifies localized candlestick patterns, ingests pre-trade financial news sentiment, trains and evaluates candidate deep learning sequence architectures, constructs equal-weighted and mean-variance portfolios, and runs walk-forward backtests with realistic execution friction.

```
                    +------------------------------------------+
                    |             NSE EOD Bhavcopy             |
                    |        (15-Yr Adjusted OHLCV)            |
                    +--------------------+---------------------+
                                         |
                                         v
                    +------------------------------------------+
                    |           Feature Engineering            |
                    |  - 14 Technical Factors (RSI, MACD, etc) |
                    |  - Relative Strength vs Benchmark        |
                    |  - 3 Market Regimes (Bull/Bear/Neutral)  |
                    |  - 5 Local Candlestick Patterns          |
                    +--------------------+---------------------+
                                         |
         +-------------------------------+-------------------------------+
         |                                                               |
         v                                                               v
+------------------------------------+         +------------------------------------+
|      Deep Sequence Pipeline        |         |       Tabular Factor Engine        |
|  20-Day Lookback Sequence Windows  |         |  Current Cross-Sectional Factors   |
|  (OHLCV + Technical Series Matrix) |         |  (Momentum, Volatility, Regime)    |
+-----------------+------------------+         +-----------------+------------------+
                  |                                              |
                  |     +----------------------------------+     |
                  |     |    Pre-Trade News Sentiment      |     |
                  |     |  - Article Counts (Pos/Neg/Neu)  |     |
                  |     |  - Lexicon-Weighted Score        |     |
                  |     |  - Strictly t_pub < t_forecast   |     |
                  |     +----------------+-----------------+     |
                  |                      |                       |
                  +----------------> [*] <-----------------------+
                                     |
                                     v
                  +--------------------------------------+
                  |   Hybrid Architecture Late Fusion   |
                  |  BiGRU / LSTM + Transformer Attention|
                  |  Fused with Dense Tabular Projection |
                  +------------------+-------------------+
                                     |
                    +----------------+----------------+
                    |                                 |
                    v                                 v
         +--------------------+             +--------------------+
         | Forward Return (%) |             |  Up/Down Direction |
         |   (5-Day Ahead)    |             |   Binary (0 / 1)   |
         +--------------------+             +--------------------+
```

---

## 2. Data Pipeline & Ingestion

### 2.1 Primary Market Data
- **Sources**: Direct NSE bhavcopy API (`src/data/nse_direct.py`) and historical CSV archives (`data/raw/*.NS.csv`).
- **Assets**: Core liquid large-cap NSE equities across major sectors:
  - `RELIANCE` (Energy / Conglomerates)
  - `TCS` (Information Technology Services)
  - `HDFCBANK` (Banking & Financial Services)
  - `ITC` (FMCG / Diversified)
  - `SUNPHARMA` (Healthcare / Pharmaceuticals)
  - `^NSEI` (NIFTY 50 Benchmark Index)
- **Time Horizon**: Over 15 years of daily trading history (2010 to 2025), comprising over 3,700 trading bars per asset.
- **Fields Ingested**: Date, Open, High, Low, Close, Adjusted Close, Volume.

### 2.2 Preprocessing & Temporal Alignment
- Sorted strictly chronologically.
- Missing bars filled using forward-fill followed by backward-fill to prevent lookahead interpolation.
- Adjusted Close is used to calculate returns, accounting for splits, bonuses, and corporate actions.

---

## 3. Feature Engineering Pipeline

The feature pipeline (`src/features/pipeline.py`) transforms raw market series into a rich tabular and sequential representation:

### 3.1 Technical Indicators (`src/features/technical.py`)
1. **Momentum**:
   - `RSI_14`: 14-period Relative Strength Index.
   - `ROC_5`, `ROC_20`: 5-day and 20-day Rate of Change.
2. **Trend**:
   - `SMA_20`, `SMA_50`, `EMA_21`: Moving averages and their ratios to price (`Close / SMA_20 - 1`).
   - `MACD_12_26`, `MACD_Signal_9`, `MACD_Hist`: Moving Average Convergence Divergence.
3. **Volatility**:
   - `ATR_14`: Average True Range normalized by closing price.
   - `Bollinger_Bands`: 20-period upper, lower, and $\%B$ width.
   - `Rolling_Volatility_20`: Annualized 20-day standard deviation of log returns.
4. **Volume Dynamics**:
   - `Volume_Ratio_20`: Volume relative to its 20-day rolling mean.
   - `OBV`: On-Balance Volume normalized by rolling window.

### 3.2 Market Regime & Relative Strength (`src/features/regimes.py`)
- Benchmark index (`^NSEI`) 200-day SMA and 21-day momentum are evaluated to classify each bar into one of three market regimes:
  - **Bull Regime**: Price > 200 SMA and positive 21-day momentum.
  - **Bear Regime**: Price < 200 SMA and negative 21-day momentum.
  - **Sideways/Consolidation**: Mixed momentum and moving average signals.
- **Relative Strength**: Stock 20-day excess return relative to the NIFTY 50 index.

### 3.3 Candlestick Edge & Pattern Detection (`src/edges/patterns.py`)
Deterministic algorithmic pattern filters detect 5 localized structures:
- Bullish Engulfing
- Bearish Engulfing
- Hammer / Reversal Pinbar
- Morning Star
- Breakout above 20-day High

---

## 4. Financial News Sentiment Implementation

### 4.1 Ingestion & Temporal Cutoff (`src/data/news_fetcher.py`)
- Ingests financial headlines and news releases per ticker from RSS feeds and historical financial news archives.
- **Strict Anti-Leakage Invariant**: Only articles published strictly prior to the prediction timestamp ($t_{\text{article}} < t_{\text{prediction}}$) are admitted. No future or contemporary intra-day news is permitted.

### 4.2 NLP Scoring (`src/features/sentiment.py`)
- Analyzes headlines using a financial domain lexicon combined with polarity scoring.
- Incorporates market-specific keywords (e.g., *surge, breakout, order win, profit up, margin expansion* vs. *slump, plunge, probe, downgrade, loss*).
- Outputs:
  - `Sentiment_Score`: Continuous $[-1.0, +1.0]$ aggregated sentiment.
  - `Sentiment_Positive`: Count of bullish articles.
  - `Sentiment_Negative`: Count of bearish articles.
  - `Sentiment_Neutral`: Count of neutral articles.
  - `Sentiment_ArticleCount`: Total news volume in the lookback window.
  - `Sentiment_Trend_Improving`: Binary indicator of 5-day sentiment momentum.

---

## 5. Candidate Deep Learning Architectures

The benchmark suite (`src/models/benchmark_suite.py`) implements 7 candidate architectures evaluated under identical conditions:

### 5.1 Baseline Sequence Models
1. **Pure LSTM**: 2-layer Long Short-Term Memory network with hidden dimension 48.
2. **Pure GRU**: 2-layer Gated Recurrent Unit network with hidden dimension 48.
3. **Pure Transformer**: Multi-head self-attention encoder (4 heads, 2 layers, positional encodings) processing 20-day sequence windows.

### 5.2 Hybrid Architectures
4. **LSTM + Transformer**: Recurrent LSTM state encoding followed by multi-head self-attention pooling.
5. **GRU + Transformer**: Gated Recurrent Unit sequence filtering followed by self-attention dynamic weighting.
6. **CNN + LSTM**: 1D Convolutional feature extractors capturing localized price patterns feeding an LSTM sequential layer.
7. **Multi-Input Hybrid (Proposed Primary Architecture)**:
   - **Branch 1 (Sequential)**: 20-day lookback sequence of OHLCV + technical indicators processed via bidirectional GRU and self-attention pooling.
   - **Branch 2 (Cross-Sectional Tabular)**: Current snapshot of technical factors, regime flags, pattern indicators, and news sentiment features processed via a dense Multi-Layer Perceptron (MLP).
   - **Fusion Layer**: Late-stage concatenation and projection through dense layers with dropout (0.2) to dual prediction heads.

### 5.3 Prediction Targets
- **Regression Target**: 5-day forward return: $y_{\text{ret}} = \frac{P_{t+5} - P_t}{P_t}$.
- **Classification Target**: Binary price direction: $y_{\text{dir}} = \mathbb{I}(y_{\text{ret}} > 0)$.
- **Loss Function**: Multi-task joint loss: $\mathcal{L} = \text{MSE}(y_{\text{ret}}, \hat{y}_{\text{ret}}) + \lambda \text{BCE}(y_{\text{dir}}, \hat{y}_{\text{dir}})$, with $\lambda = 1.0$.

---

## 6. Model Selection & Decision Logic

- Models are ranked using a multi-objective composite score ($0\text{–}100$):
  $$\text{Composite Score} = 0.30 \cdot \text{Sharpe} + 0.25 \cdot \text{DirAcc} + 0.20 \cdot \text{Return} + 0.15 \cdot \text{WinRate} - 0.10 \cdot \text{MaxDD}$$
- The winning model is determined strictly objectively by empirical score without manual preference.

---

## 7. Backtesting Methodology & Execution Model

The backtest engine (`src/portfolio/engine.py`) operates with realistic transaction friction:
- **Trade Trigger**: Long position initiated when model prediction probability $\hat{p} \ge \text{threshold}$ (default $0.50$).
- **Holding Period**: Fixed horizon (default 15 trading days) or stop-loss / take-profit exit.
- **Transaction Costs**: Explicit brokerage and regulatory charges ($0.05\%$, $0.10\%$, and $0.20\%$ of trade turnover).
- **Execution Timing**: Trade entered on the subsequent bar's Open price, eliminating same-bar execution bias.
- **Metrics Calculated**: Total Return, CAGR, Sharpe Ratio, Sortino Ratio, Maximum Drawdown, Win Rate, Profit Factor, Trade Count.

---

## 8. Daily Scanner & Persistence

- Scans candidate stock universe daily (`src/scanner.py`).
- Assigns a 0–100 reliability score based on model conviction, technical setup, news sentiment, and risk/reward.
- Recommendations are appended to `data/daily_picks.json` (`src/scanner_tracker.py`) and verified across forward realized returns.
