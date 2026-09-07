# Research Contribution & Theoretical Foundation

## Project Title
**Stock Price Prediction Using an Advanced Hybrid Deep Learning Framework**

---

## 1. Research Problem

Forecasting financial equity returns and price trajectory is fundamentally challenging due to:
1. **Low Signal-to-Noise Ratio & Non-Stationarity**: Asset returns exhibit time-varying volatility, structural regime shifts, and leptokurtic return distributions.
2. **Representational Mismatch**: Financial markets contain both sequential temporal information (short-term price momentum, volatility clustering) and static cross-sectional factors (macro market regime, relative strength vs. index, candlestick edge structures). Single-stream models (e.g., pure LSTM or pure MLP) fail to process both modalities with equal efficacy.
3. **Data Leakage in Prior Literature**: Numerous published financial machine learning studies inadvertently introduce lookahead bias through non-chronological train/test splits, feature scaling across the entire dataset, or ignoring return overlap horizons.

---

## 2. Research Gap

A critical review of the financial machine learning literature identifies the following gaps:

| Domain | Existing Literature Practice | Inherent Limitation | Our Addressed Solution |
| :--- | :--- | :--- | :--- |
| **Model Architecture** | Standalone LSTM, GRU, or vanilla Transformer models evaluated in isolation. | Pure sequence models struggle with cross-sectional tabular factors and regime shifts. | Multi-modal late-fusion hybrid architecture combining temporal sequence encoding with dense factor projections. |
| **Alternative Data Integration** | News sentiment evaluated either without market data or with contemporaneous news. | High risk of lookahead bias; sentiment often overfitted on small, unverified datasets. | Strict pre-trade news cutoff ($t_{\text{article}} < t_{\text{forecast}}$) with domain-specific financial lexicon scoring. |
| **Validation Rigor** | Random $k$-fold cross-validation or simple single-split without embargo buffers. | Overlapping prediction horizons ($t+5$) leak target returns from train to test sets. | Strict chronological train/test split with an explicit $\ge 5$-day embargo buffer and expanding walk-forward validation. |
| **Economic Translation** | Research evaluated solely on statistical metrics (RMSE, Accuracy). | High statistical accuracy does not guarantee trading profitability under real-world friction. | Multi-tier friction backtesting ($0.05\%$, $0.10\%$, $0.20\%$) assessing net Sharpe, Sortino, and drawdown. |

---

## 3. Proposed Approach

We propose and evaluate a **Multi-Modal Hybrid Deep Learning Framework** for multi-day equity forecasting:
1. **Dual-Branch Encoding**:
   - **Branch 1 (Temporal Sequence)**: Ingests 20-day sequential feature matrices through recurrent (BiGRU/LSTM) and self-attention layers to capture dynamic temporal dependencies.
   - **Branch 2 (Cross-Sectional & Sentiment)**: Ingests normalized technical indicators, benchmark regime classifications, candlestick pattern edges, and pre-trade news sentiment via dense projection layers.
2. **Late-Stage Multimodal Fusion**: Concatenates sequence representations with tabular embeddings before projecting through dense regularization layers.
3. **Multi-Task Optimization**: Jointly trains on 5-day continuous return regression (MSE) and binary directional movement (BCE) to stabilize gradient updates.
4. **Objective Empirical Model Selection**: An automated multi-factor scoring function selects the optimal candidate without manual bias.

---

## 4. Formal Research Questions (RQs)

To validate the framework, we formulate four precise research questions:

- **RQ1 (Architectural Edge)**: Does combining temporal recurrent layers with multi-head self-attention mechanisms outperform standalone sequence models (LSTM, GRU, Transformer) in directional forecasting accuracy and risk-adjusted efficiency?
- **RQ2 (Sentiment Value)**: Does pre-trade financial news sentiment provide quantifiable, orthogonal predictive value beyond pure quantitative OHLCV and technical features?
- **RQ3 (Feature Attribution)**: How does the progressive inclusion of market factors, technical indicators, news sentiment, and multimodal fusion alter out-of-sample performance in a controlled 5-stage ablation study?
- **RQ4 (Economic Viability under Friction)**: Does superior statistical predictive accuracy translate into sustainable risk-adjusted returns when subjected to realistic transaction friction ($0.05\%$ to $0.20\%$) and varying market regimes (Bull, Bear, Sideways)?

---

## 5. Summary of Verified Contributions

We strictly limit our claimed contributions to what is verified in the codebase and empirical experiments:
1. **Empirical Benchmarking of 7 Architectures**: Systematic evaluation of 3 standalone sequence models (LSTM, GRU, Transformer) and 4 hybrid architectures on identical 15-year NSE dataset partitions.
2. **Strict Zero-Leakage Protocol**: Implementation of an audited anti-leakage validation harness incorporating chronological train/test boundaries, isolated feature scalers, and a mandatory 5-day post-train embargo.
3. **Controlled 5-Stage Ablation**: Quantification of the marginal delta return and Sharpe contributed by each incremental feature layer.
4. **Pre-Trade News Sentiment Impact Analysis**: Side-by-side empirical test isolating the exact performance difference between market-only and market-plus-news models.
5. **Cross-Regime Robustness & Friction Matrix**: Stress-testing performance across institutional transaction fee tiers and 3 macro market regimes (Bull, Bear, Sideways).
