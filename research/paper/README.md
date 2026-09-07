# Replication & Submission Package

**Manuscript Title:** Stock Price Prediction Using an Advanced Hybrid Deep Learning Framework  
**Target Conference:** International Conference on Artificial Intelligence, Machine Learning & Cybernetics (IC-AIMLC 2026)  
**Submission Platform:** Microsoft Conference Management Toolkit (CMT)  

---

## Package Contents

```
research/
├── project_understanding.md       # Comprehensive system & feature specification
├── research_contribution.md       # Research problem, gaps, RQs, and verified claims
├── literature_review.md           # Formal literature review with Research Gap Matrix
├── final_research_audit.md        # 10-point scientific integrity and anti-leakage audit
├── scripts/
│   ├── run_research_experiments.py # Master experiment execution engine
│   └── generate_paper_figures.py   # Publication figure generator (300 DPI)
├── tables/                        # Raw experimental data exported directly from model runs
│   ├── model_comparison.csv       # 7-architecture benchmark across 5 equities
│   ├── model_comparison_aggregate.csv # Cross-asset mean metrics
│   ├── ablation_results.csv       # 5-stage feature ablation across equities
│   ├── ablation_summary.csv       # Component attribution summary
│   ├── news_sentiment_results.csv # Pairwise market only vs. market + news evaluation
│   ├── walk_forward_results.csv   # 3-fold chronological walk-forward metrics
│   ├── backtest_results.csv       # 135 backtest configurations (fees, cutoffs, days)
│   ├── daily_scanner_results.csv  # Historical recommendation accuracy tracker
│   └── robustness_results.csv     # Stress matrix across fee tiers and macro regimes
└── paper/
    ├── manuscript.docx            # Editable IEEE-style publication manuscript
    ├── manuscript.md              # Markdown source of full paper text
    ├── references.bib             # Verified BibTeX bibliography
    ├── README.md                  # This replication guide
    └── figures/                   # Publication-quality 300 DPI vector-styled charts
        ├── fig1_system_architecture.png
        ├── fig2_model_benchmarks.png
        ├── fig3_feature_ablation.png
        ├── fig4_news_sentiment_effect.png
        ├── fig5_walk_forward_regimes.png
        ├── fig6_backtest_friction.png
        └── fig7_regime_stress.png
```

---

## Instructions for Complete Reproduction

To reproduce all experimental tables, figures, and manuscripts from scratch, execute the following commands in the project root:

### 1. Execute Empirical Experiments
```powershell
python research/scripts/run_research_experiments.py
```
*Output*: Generates all 7 genuine CSV result tables in `research/tables/`.

### 2. Render Publication Figures (300 DPI)
```powershell
python research/scripts/generate_paper_figures.py
```
*Output*: Generates 7 high-resolution charts in `research/paper/figures/`.

### 3. Compile IEEE-Formatted Word Manuscript
```powershell
python research/paper/generate_docx_manuscript.py
```
*Output*: Compiles `research/paper/manuscript.docx` with embedded tables and figures.

### 4. Verify Anti-Leakage Invariants
```powershell
python tests/test_leakage.py
```
*Output*: Validates chronological boundaries, feature scaler isolation, and the $\ge 5$-day post-training embargo buffer.
