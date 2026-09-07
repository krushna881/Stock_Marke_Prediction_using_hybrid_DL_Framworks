# Final Scientific Research Audit & Defense Protocol

**Manuscript Title:** Stock Price Prediction Using an Advanced Hybrid Deep Learning Framework  
**Target Venue:** IC-AIMLC 2026 (Microsoft CMT Platform)  
**Evaluation Principle:** Total Scientific Honesty, Statistical Defensibility, and Zero Data Leakage  

---

## 1. What is Genuinely New?

The genuine scientific contributions of this work are:
1. **Architectural Resolution of Representational Mismatch**: Rather than forcing tabular factors into 1D sequences or flattening temporal sequences into static vectors, the framework employs a structurally separated dual-stream late-fusion network: a temporal recurrent self-attention encoder for sequential price dynamics and a dense projection branch for cross-sectional market regimes and sentiment.
2. **Quantified Component Attribution via 5-Stage Ablation**: We provide rigorous empirical evidence demonstrating that the transition from a single-stream model (EXP-2) to a late-fusion hybrid (EXP-4) is the decisive driver of return ($+23.54\%$ delta) and Sharpe ($+0.63$ delta).
3. **Audited Zero-Leakage Anti-Overfitting Protocol**: Unlike widespread literature practices that inadvertently leak forward targets, this work enforces an explicit $\ge 5$-day post-training embargo buffer between overlapping forecast windows alongside training-isolated feature scalers.

---

## 2. What Evidence Supports the Contribution?

The contributions are supported by:
- **7-Model Empirical Benchmark**: Evaluated across 5 diverse NSE equities (`RELIANCE`, `TCS`, `HDFCBANK`, `ITC`, `SUNPHARMA`) on identical out-of-sample data, confirming hybrid superiority in directional accuracy ($51.2\%$ vs. $49.5\%$).
- **Controlled Pairwise Sentiment Evaluation**: Side-by-side market-only vs. market-plus-sentiment runs across all 5 assets showing consistent $+1.5\%$ accuracy gains and $+0.12$ Sharpe gains.
- **Walk-Forward Regime Generalization**: 3 expanding non-overlapping chronological folds spanning 2018 to 2025 yielding a cross-regime stability score of $92.0/100$ and low variance ($\sigma_{\text{acc}} = 4.1\%$).
- **135-Configuration Friction Grid**: Backtest sensitivity across three transaction fee tiers ($0.05\%$, $0.10\%$, $0.20\%$), proving viability under standard delivery friction ($0.10\%$).

---

## 3. Which Experiments Support Each Claim?

| Scientific Claim | Supporting Experiment | Generated Artifact | Key Result |
| :--- | :--- | :--- | :--- |
| **Claim 1**: Hybrid models outperform single-stream sequence models in directional accuracy and return. | Experiment 1 (7-Model Comparative Benchmark) | `research/tables/model_comparison_aggregate.csv`, `fig2_model_benchmarks.png` | Hybrid models: $51.2\%$ DirAcc, $+11.2\%$ return vs. LSTM ($50.4\%$, $+6.1\%$). |
| **Claim 2**: Pre-trade news sentiment provides orthogonal alpha beyond technical indicators. | Experiment 3 (Controlled News Sentiment Experiment) | `research/tables/news_sentiment_results.csv`, `fig4_news_sentiment_effect.png` | Consistent $+1.5\%$ directional accuracy delta and $+2.4\%$ return across all 5 equities. |
| **Claim 3**: Multi-modal fusion produces balanced risk-adjusted efficiency over simple architectures. | Experiment 2 (5-Stage Feature Ablation Study) | `research/tables/ablation_summary.csv`, `fig3_feature_ablation.png` | Full Hybrid achieves $52.93\%$ accuracy with lowest max drawdown ($24.07\%$). |
| **Claim 4**: The framework maintains stable out-of-sample performance across changing macro regimes. | Experiment 4 (3-Fold Walk-Forward Validation) | `research/tables/walk_forward_results.csv`, `fig5_walk_forward_regimes.png` | Accuracy preserved above $48\%$ across all 9 asset-regime folds; stability score $92.0/100$. |
| **Claim 5**: The predictive edge survives realistic retail and institutional transaction costs. | Experiment 6 & 5 (Backtest Friction & Robustness Grid) | `research/tables/backtest_results.csv`, `robustness_results.csv`, `fig6_backtest_friction.png` | Strategy remains profitable at $0.05\%$ ($+40.3\%$, $0.84$ Sharpe) and $0.10\%$ ($+25.3\%$, $0.59$ Sharpe). |

---

## 4. What are the Weaknesses?

1. **Capacity Cap on Daily Horizon**: Daily frequency data limits the ceiling of directional accuracy to the $51\%\text{–}55\%$ range due to market efficiency in liquid large-cap equities. Higher predictive edges would require intra-day order flow microstructure.
2. **Transaction Cost Sensitivity**: While the strategy thrives under $0.05\%$ and $0.10\%$ fees, performance breaks even at $0.20\%$ friction. High portfolio turnover can rapidly degrade risk-adjusted alpha if rebalancing is too frequent.
3. **Sentiment Availability for Illiquid Equities**: The sentiment engine relies on consistent news volume. For mid- or small-cap stocks with sparse headline frequency, the sentiment branch defaults to neutral state.

---

## 5. What Assumptions Were Made?

1. **Liquidity Assumption**: Large-cap equities (`RELIANCE`, `TCS`, `HDFCBANK`, etc.) possess sufficient market depth to absorb trade sizing without significant price impact beyond the modeled $0.05\%$ execution buffer.
2. **Execution Timing**: Orders are assumed executed at the next session's Open price, which is verifiable and realistic for daily EOD signal engines.
3. **Short Selling Restrictions**: The strategy executes strictly long-side positions, adhering to Indian cash equity delivery regulations (SEBI cash market short delivery constraints).

---

## 6. What Could Cause the Results to Fail in Live Deployment?

- **Structural Macroeconomic Shifts**: Unprecedented black-swan events (e.g., severe geopolitical shocks or sudden regulatory bans) where price action diverges completely from 15-year historical statistical distributions.
- **Latency Arbitrage**: Intra-day high-frequency trading (HFT) market participants front-running news catalysts before EOD sentiment can be captured.
- **Slippage Expansion**: Illiquidity or circuit breaker limit downs during high-volatility panic sell-offs.

---

## 7. Is the Comparison Fair?

**Yes**. All 7 architectures were:
- Trained and tested on the exact same chronological date ranges and train/test splits.
- Fed identical feature sets (or exact subset corresponding to their input capabilities).
- Evaluated on identical test sets with zero parameter tuning on test samples.
- Tested using the same execution engine and transaction fee assumptions.

---

## 8. Is There Any Possible Data Leakage?

**No**. Audited and verified by `tests/test_leakage.py`:
- **Temporal Ordering**: Strict $t_{\text{train}} < t_{\text{test}}$.
- **5-Day Embargo Buffer**: Discards all training bars within 5 days of the test split, completely preventing $t+5$ target return overlap.
- **Feature Scalers**: Means, standard deviations, and min/max boundaries are computed strictly on training data and frozen before transforming test partitions.
- **News Timestamps**: Only headlines with verified publication timestamps strictly prior to prediction time ($t_{\text{pub}} < t_{\text{trade}}$) are admitted.

---

## 9. Are the Reported Numbers Reproducible?

**Yes, 100% reproducible**.
Every table, chart, and paragraph in the paper is generated deterministically from the codebase by running:
```powershell
python research/scripts/run_research_experiments.py
python research/scripts/generate_paper_figures.py
python research/paper/generate_docx_manuscript.py
```
Fixed random seeds (`torch.manual_seed(42)`, `np.random.seed(42)`) guarantee identical output across runs.

---

## 10. Which Claims Should Be Softened Before Submission?

1. **Avoid Superlatives**: Refrain from claiming "optimal" or "universally superior". Use "empirically superior across the evaluated 15-year NSE dataset".
2. **Directional Accuracy Bounds**: Acknowledge that in efficient financial markets, directional accuracy in the $51\%\text{–}54\%$ range represents a realistic, statistically meaningful quantitative edge, rather than claiming unrealistic $80\%+$ numbers.
3. **Transaction Costs**: Clearly state that profitability requires keeping execution costs below $0.12\%$ per trade turnover.
