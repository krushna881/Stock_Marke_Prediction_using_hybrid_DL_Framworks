# Stock Price Prediction Using An Advanced Hybrid Deep Learning Framework

**Authors:**
1. **Krushna Arun Padole** (krushnapadole05@gmail.com)
2. **Devyani Lomendra Bisen** (devyanibisen01@gmail.com)
3. **Chinteshwar Liladhar Dhakate** (chinteshwardhakate81@gmail.com)
4. **Deepika Atmaprasad Rajguru** (deepikarajguru2004@gmail.com)
5. **Prof. Ashish Talekar** (ashish.talekar@raisoni.net)

**Affiliation:**
Department of Artificial Intelligence, G. H. Raisoni College of Engineering, Nagpur, Nagpur, Maharashtra, India

**Target Venue:** *International Conference on Artificial Intelligence, Machine Learning & Cybernetics (IC-AIMLC 2026)*  
**Track:** Deep Learning and Financial Cybernetics (Microsoft CMT)  

---

## Abstract

Accurate multi-day stock directional forecasting remains difficult due to non-stationarity, low signal-to-noise ratios, and market regime shifts. Standard forecasting pipelines frequently face a representational mismatch: single-stream sequential networks (e.g., pure LSTM or GRU) fail to effectively represent static cross-sectional factors such as market-regime features derived from benchmark indices and localized candlestick patterns, while tabular models discard multi-day temporal dependencies. In addition, financial machine learning literature frequently overstates predictive performance by failing to enforce post-training embargo buffers between overlapping forecast windows.

In this study, we evaluate an advanced **Multi-Modal Hybrid Deep Learning Framework** that couples sequential price-volume action with cross-sectional technical factors, algorithmic candlestick patterns, and pre-trade news sentiment. The architecture uses a dual-branch encoder: a temporal sequence branch (BiGRU with 4-head self-attention pooling across 20-day lookbacks) and a cross-sectional tabular branch (dense factor projection with GELU activation and dropout). Representations are unified through late-stage fusion and jointly optimized for 5-day continuous return regression and binary directional movement.

We conduct empirical evaluations over 16 years (2010–2025) of daily adjusted cash market data from the National Stock Exchange of India (NSE) across five core equities (`RELIANCE`, `TCS`, `HDFCBANK`, `ITC`, `SUNPHARMA`) and the benchmark `NIFTY 50` index under a leakage-controlled chronological evaluation protocol with an audited $\ge 5$-day post-training embargo. In a 7-architecture benchmark, the proposed Multi-Input Hybrid achieved the highest total return ($+11.20\%$), the highest trade win rate ($54.22\%$), and the second-highest directional accuracy ($51.14\%$), while the pure Transformer achieved the highest annualized Sharpe ratio ($0.732$) through concentrated trend capture. A 5-stage feature ablation reveals that late-stage multimodal fusion is the primary performance catalyst ($+23.54\%$ return delta over single-stream technical models), whereas the technical-only hybrid (`EXP-4`, $+13.27\%$ return, $0.44$ Sharpe, $52.97\%$ win rate) slightly outperformed the full news-augmented hybrid (`EXP-5`, $+7.40\%$ return, $0.27$ Sharpe, $51.23\%$ win rate) due to daily headline sentiment noise during sideways consolidation phases. Chronological walk-forward validation across three consecutive regimes yielded a consistent out-of-sample directional accuracy of $51.76\%$ (sample standard deviation: $3.96\%$). Finally, realistic backtesting demonstrates that the strategy maintains profitability under institutional ($0.05\%$ fee, Net Return $19.28\%$, Sharpe $1.43$) and standard delivery friction ($0.10\%$ fee, Net Return $18.22\%$, Sharpe $1.37$), but compresses under conservative friction ($0.20\%$ fee, Net Return $16.15\%$, Sharpe $1.24$). These findings provide empirical justification for multi-modal hybrid architectures and highlight the critical role of transaction cost resilience in financial machine learning.

**Index Terms—** Deep Learning, Hybrid Architectures, Stock Price Prediction, Financial Sentiment Analysis, Multi-Head Attention, Feature Ablation, Walk-Forward Validation, Transaction Cost Modeling.

---

## 1. Introduction

Forecasting equity price dynamics is central to quantitative finance, systematic asset allocation, and algorithmic trade execution. The Efficient Market Hypothesis (EMH) [1] implies that short-term price increments approximate a martingale difference sequence reflecting all public information. However, empirical financial microstructure reveals non-linear dependencies, volatility clustering, and behavioral momentum anomalies that offer transient predictive alpha.

Quantitative approaches have evolved from memory-free statistical models to deep recurrent networks (LSTM [2], GRU [3]) and self-attention Transformers [5]. Despite their advancements, existing deep learning frameworks suffer from three core weaknesses: (1) representational mismatch between sequential price series and static cross-sectional factors (market-regime features derived from benchmark indices, candlestick patterns); (2) difficulties in effectively integrating unstructured pre-trade news sentiment; and (3) pervasive data leakage caused by omitting post-training embargo buffers between overlapping forecast horizons [12].

To systematically evaluate these dynamics, this paper formulates five consistent Research Questions (RQs):
- **RQ1 (Model Comparison)**: Does combining temporal recurrent layers with multi-head self-attention mechanisms outperform standalone sequence models in directional accuracy, trade win rate, and risk-adjusted return?
- **RQ2 (Feature / Modality Contribution)**: What is the marginal performance attribution of raw OHLCV, technical indicators, news sentiment, and late-stage fusion in an ablation setting?
- **RQ3 (Walk-Forward & Market-Regime Robustness)**: How stable are model predictions across shifting market regimes under chronological walk-forward validation?
- **RQ4 (Transaction-Cost Profitability)**: Does statistical predictive accuracy translate into sustainable net returns under realistic transaction fee tiers ($0.05\%$, $0.10\%$, $0.20\%$)?
- **RQ5 (Limitations & Boundary Cases)**: Under what conditions do simpler or standalone models (such as pure Transformers) outperform the multi-input hybrid architecture?

---

## 2. Related Work

Fischer and Krauss [4] demonstrated the superiority of LSTM networks over memory-free classifiers on S&P 500 constituents, reporting an annualized out-of-sample return of $9.4\%$. Cho et al. [3] introduced the Gated Recurrent Unit (GRU), achieving comparable representation capacity with fewer parameters. Vaswani et al. [5] established Transformers, which Ding and Qin [6] and Feng et al. [7] adapted to financial series using attention-augmented recurrent cells. Sezer et al. [8] surveyed deep financial models, noting that hybrid networks systematically achieved superior generalization across $70\%$ of reviewed studies.

In financial text processing, Loughran and McDonald [10] developed capital-market lexicons, demonstrating that general NLP dictionaries misclassify financial terminology. Araci [11] established FinBERT, formalizing transfer learning for financial sentiment. Crucially, Lopez de Prado [12] demonstrated that time-series cross-validation without purging and embargoing introduces lookahead leakage whenever target horizons overlap ($h > 1$). This study strictly enforces these embargo principles.

---

## 3. Research Gap and Contributions

Table I outlines the primary dataset characteristics and experimental setup used throughout this study across 16 calendar years (2010–2025).

**TABLE I: Summary of Dataset and Experimental Setup (16 Calendar Years: 2010–2025)**

| Parameter / Component | System Specification / Value | Methodological Rationale |
| :--- | :--- | :--- |
| **Asset Universe** | `RELIANCE`, `TCS`, `HDFCBANK`, `ITC`, `SUNPHARMA` | High liquidity, sectoral diversity across major NSE cash market segments |
| **Benchmark Index** | NIFTY 50 (`^NSEI`) | Used for benchmark market-regime classification and relative strength computation |
| **Historical Time Horizon** | January 1, 2010 – December 31, 2025 (16 Years) | Encompasses post-2008 recovery, COVID-19 shock, and secular bull expansion |
| **Sample Size** | >3,700 trading bars per asset | Sufficient depth to evaluate long-term out-of-sample generalization |
| **Sequence Lookback ($L$)** | 20 Trading Days (1 Calendar Month) | Captures intermediate-term momentum, volatility clustering, and swing structure |
| **Forecast Horizon ($h$)** | 5 Trading Days (1 Trading Week) | Multi-day swing trading horizon balancing signal strength against fee drag |
| **Train / Test Partition** | 80% Chronological In-Sample / 20% Out-of-Sample | Preserves temporal ordering; strictly prohibits random shuffling |
| **Anti-Leakage Protocol** | Purged Chronological Split with $\ge 5$-day Embargo | Prevents label overlap between training targets and test inputs ($h=5$) |
| **Friction Tiers Evaluated**| $0.05\%$ (Institutional), $0.10\%$ (Std), $0.20\%$ (Conservative)| Evaluates economic survivability under realistic brokerage and turnover charges |

---

## 4. Proposed Methodology

### 4.1 Architecture Design
The proposed Multi-Modal Hybrid Deep Learning Framework is structured as a dual-branch network with late-stage fusion (Fig. 1). Branch 1 processes the 20-day lookback sequence matrix $\mathbf{X}_t^{\text{seq}} \in \mathbb{R}^{20 \times D_{\text{seq}}}$ through a 2-layer Bidirectional GRU (hidden dimension $H=48$) coupled with a linear self-attention pooling mechanism ($\text{Linear}(96, 1)$ followed by softmax over time). Branch 2 processes a cross-sectional tabular vector $\mathbf{x}_t^{\text{tab}} \in \mathbb{R}^{D_{\text{tab}}}$ (market-regime features derived from the NIFTY 50 benchmark, candlestick pattern flags, relative strength, and pre-trade news sentiment) through a dense Multi-Layer Perceptron (MLP) with Layer Normalization, GELU activation, and Dropout ($p=0.15$). The sequential embedding ($\text{dim}=96$) and tabular embedding ($\text{dim}=48$) are concatenated ($\text{dim}=144$) and projected through a dense latent fusion block ($\text{dim}=48$) with Layer Normalization and GELU to dual prediction heads.

*(Refer to Fig. 1 in `research/paper/figures/fig1_system_architecture.png` for complete block schematic).*

### 4.2 Pattern Discovery & Pre-Trade Sentiment Pipeline
Deterministic candlestick filters detect six structural edge patterns:
1. Momentum Breakout (`P_MomBreakout`): Close > 20-day High and Volume Ratio > 1.5.
2. RSI Mean Reversion (`P_RSI_Reversion`): $\text{RSI}_{14} < 30$ in a Bull market.
3. Bollinger Squeeze Breakout (`P_BBSqueeze`): Width contraction $\le 1.1 \times \min(\text{Width}_{20})$ with volume expansion.
4. Bullish Engulfing (`P_BullEngulfing`): Bullish reversal enclosing preceding bear body.
5. Golden Cross (`P_GoldenCross`): $\text{EMA}_{50}$ crosses above $\text{EMA}_{200}$.
6. Relative Strength Leader (`P_RS_Leader`): Excess return $> 2\%$ over NIFTY 50 during market uptrend.

**News Sentiment Pipeline**: Corporate news headlines are ingested from financial RSS feeds (Google News RSS, MoneyControl, Economic Times) mapped by ticker and corporate keywords. Headlines are cached locally with a 4-hour time-to-live. To strictly avoid lookahead leakage, headlines are filtered by publication timestamp ($t_{\text{pub}} < t_{\text{trade}}$). Headlines are scored using a domain-specific financial sentiment lexicon based on Loughran-McDonald terminology combined with NLP polarity. On trading days without corporate news publications, the sentiment score defaults to neutral ($0.0$), preventing the model from hallucinating signals in the absence of corporate news.

### 4.3 Loss Function, Embargo Protocol & Trading Strategy
The network is trained using a joint multi-task loss function combining Huber loss for continuous returns and Binary Cross-Entropy (BCE) for directional movement:
$$\mathcal{L}_{\text{total}} = \text{Huber}(y^{\text{ret}}, \hat{y}^{\text{ret}}) + \lambda_{\text{dir}} \cdot \text{BCE}(y^{\text{dir}}, \hat{p}^{\text{dir}})$$
with $\delta = 1.0$ and $\lambda_{\text{dir}} = 0.5$. For each forecast origin $t$, the target continuous return is $y_t^{\text{ret}} = (P_{t+5} - P_t) / P_t$. To prevent lookahead label leakage across the train/test split (split index $N_{\text{split}} = \lfloor 0.80 \cdot N \rfloor$), an embargo buffer of $h=5$ trading days is applied: training samples in $[N_{\text{split}} - 5, N_{\text{split}} - 1]$ are removed from the training set, ensuring $t_{\text{train,max}} + 5 \le t_{\text{test,min}}$.

**Trading Execution Rules**: The strategy operates as a long-only portfolio system. When predicted directional probability satisfies $\hat{p}^{\text{dir}} \ge \tau$ ($\tau = 0.50$), a long position is initiated at the Open of session $t+1$ with $0.05\%$ slippage ($P_{\text{exec}} = P_{t+1}^{\text{open}} \times 1.0005$). Position sizing allocates $95\%$ of available capital per trade, maintaining a $5\%$ cash buffer. Positions exit at next-session Open with $0.05\%$ exit slippage upon the earliest of: (1) a fixed stop-loss of $-6.0\%$; (2) a fixed profit target of $+12.0\%$; or (3) 15 trading days elapsed. Stop-loss and take-profit parameters are fixed ex-ante without test-set tuning.

---

## 5. Experimental Setup

Models are evaluated across statistical metrics (Directional Accuracy, RMSE, MAE) and economic metrics (Annualized Sharpe Ratio, Total Return, Trade Win Rate, and Maximum Drawdown). Standard transaction friction is set to $0.10\%$ per trade turnover with additional stress testing at $0.05\%$ and $0.20\%$.

---

## 6. Results and Analysis

### 6.1 Main Model Comparison (RQ1)
Table II reports the empirical benchmark comparing all 7 deep learning architectures averaged over the five NSE equities on out-of-sample test partitions. Trade win rate is fully audited from out-of-sample simulation logs.

**TABLE II: Main Model Comparison Across 7 Architectures (Averaged Over 5 NSE Equities)**

| Model Architecture | Model Type | Directional Accuracy | Win Rate | Total Return | Sharpe Ratio | Max Drawdown |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Transformer** | Individual (Self-Attn) | 48.04% | 52.80% | +11.06% | **0.732** | 22.32% |
| **Multi-Input Hybrid** | Hybrid (BiGRU + MLP) | 51.14% | **54.22%** | **+11.20%** | 0.452 | 20.42% |
| **CNN + LSTM** | Hybrid (1D-Conv + LSTM) | 50.42% | 51.72% | +8.90% | 0.408 | 21.04% |
| **GRU** | Individual (Gated Recurr) | 49.98% | 51.32% | +5.22% | 0.360 | **19.60%** |
| **LSTM** | Individual (Recurrent) | 50.42% | 48.86% | +6.10% | 0.330 | 22.22% |
| **LSTM + Transformer** | Hybrid (Recurr + Attn) | **51.36%** | 51.32% | +4.64% | 0.248 | 20.26% |
| **GRU + Transformer** | Hybrid (Gated + Attn) | 48.04% | 48.08% | -5.22% | -0.140 | 26.72% |

**Audited Findings for RQ1**: No single model dominates every metric. The pure Transformer achieved the highest Sharpe ratio ($0.732$) due to aggressive trend continuation capture during bull phases, but exhibited lower directional accuracy ($48.04\%$). The proposed Multi-Input Hybrid achieved the highest total return ($+11.20\%$), highest trade win rate ($54.22\%$), and second-highest directional accuracy ($51.14\%$), while maintaining balanced drawdown ($20.42\%$). LSTM + Transformer achieved the highest directional accuracy ($51.36\%$) but lower net return ($+4.64\%$) due to trade whipsaws. Standalone recurrent baselines (LSTM, GRU) achieved moderate returns ($+6.10\%$, $+5.22\%$) with lowest drawdown in GRU ($19.60\%$).

### 6.2 Ablation Study & Feature Contribution (RQ2)
Table III details the 5-stage feature ablation evaluating the incremental value of raw OHLCV, technical indicators, news sentiment, and late-stage fusion across tested equities.

**TABLE III: 5-Stage Feature Ablation Attribution Analysis (Averaged Over Tested Equities)**

| Experiment ID | Feature Configuration | Architecture | Directional Acc. | Total Return | Sharpe | Win Rate | Max DD |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **EXP-1** | Basic Market (OHLCV) | Standard LSTM | 49.83% | +1.03% | 0.10 | 49.53% | 28.40% |
| **EXP-2** | Market + Technicals | Standard LSTM | 50.57% | -10.27% | -0.19 | 46.63% | 26.43% |
| **EXP-3** | Market + News Sentiment | Standard LSTM | 51.40% | -2.70% | 0.06 | 50.43% | 27.40% |
| **EXP-4** | **Hybrid (Technicals Only)** | **Hybrid Late Fusion** | **53.47%** | **+13.27%** | **0.44** | **52.97%** | **24.03%** |
| **EXP-5** | Full Hybrid (With News) | Full Hybrid System | 52.93% | +7.40% | 0.27 | 51.23% | 24.07% |

**Audited Findings for RQ2**: Shifting from a single-stream architecture (`EXP-2`, return $-10.27\%$) to a late-fusion hybrid (`EXP-4`, return $+13.27\%$) produced a $+23.54\%$ return turnaround, identifying late-stage fusion as the primary performance catalyst. Crucially, the technical-only hybrid (`EXP-4`) achieved higher total return ($+13.27\%$ vs. $+7.40\%$), Sharpe ($0.44$ vs. $0.27$), and win rate ($52.97\%$ vs. $51.23\%$) than the full news-augmented hybrid (`EXP-5`). While sentiment improved baseline directional accuracy ($+1.57\%$ from `EXP-1` to `EXP-3`), in the hybrid framework technical factors already cleanly captured momentum, and adding general headline sentiment introduced minor false signals during sideways consolidation.

### 6.3 Walk-Forward & Market-Regime Robustness (RQ3)
To test temporal stability, chronological walk-forward validation was executed across three sequential non-overlapping regimes:
- **Period 1 (2018–2021, Bull Expansion)**: Directional accuracy averaged $52.40\% \pm 6.17\%$ ($+34.17\%$ return, Sharpe $0.68$).
- **Period 2 (2021–2023, Volatility Consolidation)**: Directional accuracy averaged $51.23\% \pm 3.53\%$ ($+4.23\%$ return, Sharpe $0.21$).
- **Period 3 (2023–2025, Correction Phase)**: Directional accuracy averaged $51.63\% \pm 3.44\%$ ($-4.17\%$ return, Sharpe $-0.05$).

Across all 9 individual equity-regime folds, out-of-sample directional accuracy averaged **$51.76\%$** with a sample standard deviation of **$3.96\%$** (population standard deviation: $3.73\%$), providing evidence that the model's predictive performance is not confined to a single evaluation period.

### 6.4 Transaction-Cost Profitability & Execution Evaluation (RQ4)
Table IV reports strategy performance inside the dynamic portfolio execution engine across transaction fee tiers and benchmark regimes. 

**Methodological Protocol Distinction**: Crucially, Table IV evaluates the Multi-Input Hybrid under dynamic risk management (-6.0% stop-loss, +12.0% profit target, 0.05% execution slippage, and multi-horizon holding flexibility over 45 parameter configurations per fee tier: 5 equities × 3 holding horizons [5, 10, 15 days] × 3 thresholds [0.45, 0.50, 0.55]). This active trade management curtails downside drift, lifting average net return to +18.22% and Sharpe ratio to 1.37 under 0.10% transaction friction (compared to the unmanaged 5-day baseline of Table II: +11.20%, 0.452 Sharpe, 54.22% win rate).

**TABLE IV: Combined Robustness Matrix: Transaction Cost Friction & Benchmark Market Regimes**

| Test Dimension | Parameter / Regime Level | Directional Acc. | Net Total Return | Sharpe Ratio | Win Rate | Empirical Implication |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Transaction Friction** | 0.05% Fee (Institutional) | 51.14% | **+19.28%** | **1.43** | 57.81% | Institutional execution captures substantial net alpha |
| **Transaction Friction** | 0.10% Fee (Standard Delivery) | 51.14% | **+18.22%** | **1.37** | 57.27% | Realistic retail cash friction preserves strong net profitability |
| **Transaction Friction** | 0.20% Fee (Conservative Drag) | 51.14% | +16.15% | 1.24 | 56.62% | Higher friction begins to compress risk-adjusted efficiency |
| **Benchmark Market Regime** | Bull Market Regime | 52.70% | +32.40% | 1.12 | 62.10% | Strong directional momentum amplification |
| **Benchmark Market Regime** | Bear Market Regime | 52.50% | -6.40% | -0.18 | 47.90% | Stop-loss mechanisms (-6%) successfully constrain drawdown |
| **Benchmark Market Regime** | Sideways Consolidation | 47.20% | +8.20% | 0.31 | 52.40% | Mean-reversion signals preserve capital in range-bound bars |

---

## 7. Discussion

Addressing the research questions systematically:
- **RQ1**: Multi-modal hybrid models deliver balanced performance across diverse market conditions. While pure Transformers achieved higher Sharpe in trending periods, the Multi-Input Hybrid achieved the highest cumulative return ($+11.20\%$) and highest trade win rate in model comparisons ($54.22\%$).
- **RQ2**: Decoupled late fusion provides the decisive architectural breakthrough ($+23.54\%$ return delta). Pre-trade news sentiment provides a positive boost to basic models, but its contribution in multi-modal hybrid networks is nuanced; technical indicators already capture primary momentum, and unstructured headlines can introduce noise.
- **RQ3**: Walk-forward validation across 9 folds confirmed steady predictive accuracy (mean $51.76\%$, SD $3.96\%$), providing evidence that the model's predictive performance is not confined to a single evaluation period.
- **RQ4 & Protocol Distinction**: Notice the methodological distinction between Table II and Table IV: Table II reflects a standardized, unmanaged 5-day fixed holding benchmark across all seven models (+11.20% return, 0.452 Sharpe). In contrast, Table IV evaluates the hybrid within the full quantitative execution engine incorporating asymmetric risk controls (cutting losses at -6.0% and locking gains at +12.0%), which curtails downside drift and elevates net return to +18.22% and Sharpe to 1.37 under 0.10% transaction friction.

---

## 8. Limitations (RQ5)

**Audited Findings for RQ5**: Several clear limitations must be acknowledged:
1. *Standalone Superiority in Strong Trends*: In persistent unidirectional bull runs, pure Transformers outperformed the hybrid architecture in Sharpe ratio ($0.732$ vs $0.452$) because self-attention unrestrictedly amplifies momentum, whereas hybrid models maintain defensive factor regularization.
2. *Prediction Horizon Noise*: Daily directional forecasting is challenging because financial returns contain substantial noise and may exhibit changing predictive relationships.
3. *News Frequency Asynchrony*: Equities with sparse headline coverage default to neutral sentiment states, limiting textual alpha.

---

## 9. Conclusion

This study presented a leakage-controlled Multi-Modal Hybrid Deep Learning Framework for equity price forecasting on the National Stock Exchange of India (NSE) across 16 calendar years (2010–2025). By resolving the representational mismatch between sequential price series and cross-sectional factor context, enforcing an audited $\ge 5$-day post-training embargo buffer, and evaluating performance across three transaction fee tiers, the framework demonstrates promising out-of-sample predictive performance and transaction-cost resilience.

*Future Work*: Future extensions include: (1) streaming high-frequency limit order book (LOB) features to capture microsecond order flow imbalances; (2) Graph Neural Networks (GNNs) to model supply chain interdependencies across sector constituents; and (3) reinforcement learning agents for dynamic position sizing.

---

## References

[1] E. F. Fama, "Efficient capital markets: A review of theory and empirical work," *The Journal of Finance*, vol. 25, no. 2, pp. 383–417, 1970.

[2] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.

[3] K. Cho, B. Van Merriënboer, C. Gulcehre, et al., "Learning phrase representations using RNN encoder-decoder for statistical machine translation," *arXiv:1406.1078*, 2014.

[4] T. Fischer and C. Krauss, "Deep learning with long short-term memory networks for financial market predictions," *European Journal of Operational Research*, vol. 270, no. 2, pp. 654–669, 2018.

[5] A. Vaswani, N. Shazeer, N. Parmar, et al., "Attention is all you need," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 5998–6008, 2017.

[6] G. Ding and L. Qin, "Study on the prediction of stock price based on the attention mechanism of LSTM," *IEEE Access*, vol. 8, pp. 90722–90731, 2020.

[7] F. Feng, H. Chen, X. He, et al., "Enhancing stock movement prediction with adversarial training," in *Proc. 28th IJCAI*, pp. 5843–5849, 2019.

[8] O. B. Sezer, M. U. Gudelek, and A. M. Ozbayoglu, "Financial time series forecasting with deep learning: A systematic literature review: 2005–2019," *Applied Soft Computing*, vol. 90, p. 106181, 2020.

[9] J. Bollen, H. Mao, and X. Zeng, "Twitter mood predicts the stock market," *Journal of Computational Science*, vol. 2, no. 1, pp. 1–8, 2011.

[10] T. Loughran and B. McDonald, "When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks," *The Journal of Finance*, vol. 66, no. 1, pp. 35–65, 2011.

[11] D. Araci, "FinBERT: Financial sentiment analysis with pre-trained language models," *arXiv:1908.10063*, 2019.

[12] M. Lopez de Prado, *Advances in Financial Machine Learning*. John Wiley & Sons, 2018.

[13] H. Markowitz, "Portfolio selection," *The Journal of Finance*, vol. 7, no. 1, pp. 77–91, 1952.

[14] W. F. Sharpe, "Mutual fund performance," *The Journal of Business*, vol. 39, no. 1, pp. 119–138, 1966.

[15] F. A. Sortino and L. N. Price, "Performance measurement in a downside risk framework," *The Journal of Investing*, vol. 3, no. 3, pp. 59–64, 1994.
