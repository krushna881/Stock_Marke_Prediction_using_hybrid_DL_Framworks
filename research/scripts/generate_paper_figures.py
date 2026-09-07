import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Set clean IEEE publication styling
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.labelsize'] = 9.5
plt.rcParams['axes.titlesize'] = 10.5
plt.rcParams['xtick.labelsize'] = 8.5
plt.rcParams['ytick.labelsize'] = 8.5
plt.rcParams['legend.fontsize'] = 8.5

project_root = Path(__file__).resolve().parent.parent.parent

def ensure_fig_dir():
    fig_dir = project_root / 'research' / 'paper' / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir

def fig1_architecture(fig_dir):
    print("--> Generating Fig 1: System Architecture Diagram...")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Color palette
    c_seq = '#e6f2ff'
    c_tab = '#eafaf1'
    c_fus = '#fbf0f9'
    c_out = '#fef5e7'
    b_seq = '#1f77b4'
    b_tab = '#27ae60'
    b_fus = '#8e44ad'
    b_out = '#d35400'

    # Sequential Stream (Left)
    ax.add_patch(patches.FancyBboxPatch((0.05, 0.60), 0.38, 0.33, boxstyle="round,pad=0.02", facecolor=c_seq, edgecolor=b_seq, lw=1.5))
    ax.text(0.24, 0.89, "Sequential Temporal Stream", ha='center', weight='bold', color=b_seq, fontsize=10.5)
    ax.text(0.24, 0.83, "Inputs: 20-day OHLCV + Sequential Indicators\n(RSI, MACD, BB, ATR, Williams %R, OBV, ADX)\nShape: (Batch, 20, 18)", ha='center', fontsize=8.5)
    ax.text(0.24, 0.73, "?  Bidirectional GRU / LSTM (64 hidden units)", ha='center', weight='semibold', fontsize=8.5)
    ax.text(0.24, 0.65, "?  Multi-Head Self-Attention (4 heads, d_k=32)\n+ Temporal Average Pooling ? 128-dim Vector", ha='center', fontsize=8.5)

    # Tabular Cross-Sectional Stream (Right)
    ax.add_patch(patches.FancyBboxPatch((0.57, 0.60), 0.38, 0.33, boxstyle="round,pad=0.02", facecolor=c_tab, edgecolor=b_tab, lw=1.5))
    ax.text(0.76, 0.89, "Tabular Cross-Sectional Stream", ha='center', weight='bold', color=b_tab, fontsize=10.5)
    ax.text(0.76, 0.83, "Inputs: Static & Regime Factor Vector\n(6 Candlestick Patterns, Market Regime,\nRelative Strength vs NIFTY 50, Sentiment)\nShape: (Batch, D_tab)", ha='center', fontsize=8.5)
    ax.text(0.76, 0.73, "?  Batch Normalization + Dense Layer (64, ReLU)", ha='center', weight='semibold', fontsize=8.5)
    ax.text(0.76, 0.65, "?  Dense Projection Layer (32, ReLU)\n? 32-dim Tabular Factor Embedding", ha='center', fontsize=8.5)

    # Fusion Layer (Center)
    ax.add_patch(patches.FancyBboxPatch((0.26, 0.29), 0.48, 0.23, boxstyle="round,pad=0.02", facecolor=c_fus, edgecolor=b_fus, lw=1.5))
    ax.text(0.50, 0.48, "Late-Stage Multimodal Fusion Layer", ha='center', weight='bold', color=b_fus, fontsize=10.5)
    ax.text(0.50, 0.42, "Concatenation: [Seq Embedding (128) ? Tab Embedding (32)] ? 160-dim", ha='center', weight='semibold', fontsize=8.5)
    ax.text(0.50, 0.35, "Dense Layer (128 units, ReLU) + Dropout (p=0.3)\nJoint Representation Vector (128-dim)", ha='center', fontsize=8.5)

    # Output Heads
    ax.add_patch(patches.FancyBboxPatch((0.15, 0.04), 0.32, 0.16, boxstyle="round,pad=0.02", facecolor=c_out, edgecolor=b_out, lw=1.5))
    ax.text(0.31, 0.15, "Head 1: Return Regression", ha='center', weight='bold', color=b_out, fontsize=9.5)
    ax.text(0.31, 0.08, "Dense(1, Linear)\nLoss: MSE(5-day return)", ha='center', fontsize=8.5)

    ax.add_patch(patches.FancyBboxPatch((0.53, 0.04), 0.32, 0.16, boxstyle="round,pad=0.02", facecolor=c_out, edgecolor=b_out, lw=1.5))
    ax.text(0.69, 0.15, "Head 2: Direction Classification", ha='center', weight='bold', color=b_out, fontsize=9.5)
    ax.text(0.69, 0.08, "Dense(1, Sigmoid)\nLoss: BCE(Up / Down)", ha='center', fontsize=8.5)

    # Connecting arrows
    arrow = dict(arrowstyle="->", color="#333333", lw=1.5)
    ax.annotate("", xy=(0.38, 0.52), xytext=(0.24, 0.60), arrowprops=arrow)
    ax.annotate("", xy=(0.62, 0.52), xytext=(0.76, 0.60), arrowprops=arrow)
    ax.annotate("", xy=(0.31, 0.20), xytext=(0.42, 0.29), arrowprops=arrow)
    ax.annotate("", xy=(0.69, 0.20), xytext=(0.58, 0.29), arrowprops=arrow)

    plt.title("Fig. 1. Leakage-Controlled Multimodal Hybrid Deep Learning Architecture for Stock Forecasting", pad=12, weight='bold')
    out_path = fig_dir / 'fig1_system_architecture.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out_path}")

def fig2_model_comparison(fig_dir):
    print("--> Generating Fig 2: Model Comparison Benchmark Chart...")
    tables_dir = project_root / 'research' / 'tables'
    df = pd.read_csv(tables_dir / 'model_comparison_aggregate.csv')
    df = df.sort_values(by='composite_score', ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    y_pos = np.arange(len(df))
    colors = ['#1f77b4' if 'Multi-Input' in m else ('#4682b4' if '+' in m else '#7f7f7f') for m in df['model_name']]

    # Subplot 1: Directional Accuracy (%)
    bars1 = ax1.barh(y_pos, df['directional_accuracy_%'], color=colors, height=0.6, edgecolor='black', lw=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df['model_name'], weight='semibold')
    ax1.set_xlabel('Directional Accuracy (%)')
    ax1.set_xlim(45, 55)
    ax1.axvline(50.0, color='red', linestyle='--', alpha=0.7, label='Random Baseline (50%)')
    ax1.grid(axis='x', linestyle=':', alpha=0.6)
    ax1.set_title('(a) Out-of-Sample Directional Accuracy')
    ax1.legend(loc='lower right')

    for bar in bars1:
        w = bar.get_width()
        ax1.text(w + 0.15, bar.get_y() + 0.15, f"{w:.2f}%", va='center', fontsize=8, weight='bold')

    # Subplot 2: Sharpe Ratio
    bars2 = ax2.barh(y_pos, df['sharpe_ratio'], color=colors, height=0.6, edgecolor='black', lw=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlabel('Annualized Sharpe Ratio')
    ax2.axvline(0.0, color='black', linestyle='-', lw=0.8)
    ax2.grid(axis='x', linestyle=':', alpha=0.6)
    ax2.set_title('(b) Risk-Adjusted Sharpe Ratio')

    for bar in bars2:
        w = bar.get_width()
        offset = 0.03 if w >= 0 else -0.14
        ax2.text(w + offset, bar.get_y() + 0.15, f"{w:.3f}", va='center', fontsize=8, weight='bold')

    fig.suptitle('Fig. 2. Empirical Benchmark Across 7 Deep Learning Architectures (Cross-Asset Means)', weight='bold')
    plt.tight_layout()
    out_path = fig_dir / 'fig2_model_benchmarks.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out_path}")

def fig3_feature_ablation(fig_dir):
    print("--> Generating Fig 3: Feature Ablation Study Chart...")
    tables_dir = project_root / 'research' / 'tables'
    df = pd.read_csv(tables_dir / 'ablation_summary.csv')

    fig, ax1 = plt.subplots(figsize=(8.5, 4.5))

    stages = [f"{row['experiment_id']}" for i, row in df.iterrows()]
    labels = [
        "EXP-1: OHLCV\n(Baseline)",
        "EXP-2: Technical\n(Single-Stream)",
        "EXP-3: News\n(Single-Stream)",
        "EXP-4: Technical\n(Hybrid)",
        "EXP-5: Full\nHybrid"
    ]
    acc = df['directional_accuracy_%']
    ret = df['total_return_%']

    x = np.arange(len(stages))
    width = 0.35

    ax1.set_ylabel('Directional Accuracy (%)', color='#1f77b4', weight='bold')
    bars1 = ax1.bar(x - width/2, acc, width, label='Directional Accuracy (%)', color='#1f77b4', edgecolor='black', lw=0.8)
    ax1.set_ylim(45, 57)
    ax1.tick_params(axis='y', labelcolor='#1f77b4')
    ax1.grid(axis='y', linestyle=':', alpha=0.5)

    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h + 0.2, f"{h:.2f}%", ha='center', va='bottom', fontsize=8, weight='bold')

    ax2 = ax1.twinx()
    ax2.set_ylabel('Total Return (%)', color='#2ca02c', weight='bold')
    bars2 = ax2.bar(x + width/2, ret, width, label='Total Return (%)', color='#2ca02c', edgecolor='black', lw=0.8)
    ax2.set_ylim(-15, 20)
    ax2.axhline(0.0, color='gray', linestyle='--', lw=0.8)
    ax2.tick_params(axis='y', labelcolor='#2ca02c')

    for bar in bars2:
        h = bar.get_height()
        va = 'bottom' if h >= 0 else 'top'
        ax2.text(bar.get_x() + bar.get_width()/2., h + (0.5 if h>=0 else -1.2), f"{h:+.2f}%", ha='center', va=va, fontsize=8, weight='bold')

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    plt.title('Fig. 3. 5-Stage Controlled Ablation: Marginal Contribution Across Feature Modalities', pad=12, weight='bold')
    plt.tight_layout()
    out_path = fig_dir / 'fig3_feature_ablation.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out_path}")

def fig4_walk_forward(fig_dir):
    print("--> Generating Fig 4: Walk-Forward Validation Regimes Chart...")
    tables_dir = project_root / 'research' / 'tables'
    df = pd.read_csv(tables_dir / 'walk_forward_results.csv')

    fig, ax = plt.subplots(figsize=(8.5, 4.2))

    folds = ['Fold 1 (2018-2021)\nBull/Recovery', 'Fold 2 (2021-2023)\nSideways/Choppy', 'Fold 3 (2023-2025)\nLate Bull/Volatile']
    
    # Calculate fold stats explicitly
    accs = []
    stds = []
    rets = []
    for f in [1, 2, 3]:
        sub = df[df['fold'] == f]
        accs.append(sub['directional_accuracy_%'].mean())
        stds.append(sub['directional_accuracy_%'].std())
        rets.append(sub['total_return_%'].mean())

    accs = np.array(accs)
    stds = np.array(stds)
    rets = np.array(rets)

    x = np.arange(len(folds))
    ax.plot(x, accs, marker='o', color='#1f77b4', lw=2.5, markersize=8, label='Mean Directional Accuracy (%)')
    ax.fill_between(x, accs - stds, accs + stds, color='#1f77b4', alpha=0.15, label='Cross-Asset Variance (±1 Std Dev)')

    for i in range(len(folds)):
        ax.annotate(f"Accuracy: {accs[i]:.2f}%\nReturn: {rets[i]:+.2f}%\nStd: ±{stds[i]:.2f}%", 
                    xy=(x[i], accs[i]), xytext=(x[i], accs[i] + 1.2),
                    ha='center', fontsize=8, weight='bold', 
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8f9f9', edgecolor='#bdc3c7'))

    ax.set_xticks(x)
    ax.set_xticklabels(folds, weight='semibold')
    ax.set_ylabel('Directional Accuracy (%)')
    ax.set_ylim(44, 60)
    ax.axhline(50.0, color='red', linestyle='--', alpha=0.7, label='Random Baseline (50%)')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='lower left')
    plt.title('Fig. 4. Chronological Walk-Forward Stability Across 3 Consecutive Market Regimes (2018–2025)', pad=12, weight='bold')
    plt.tight_layout()
    out_path = fig_dir / 'fig4_walk_forward_regimes.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out_path}")

def fig5_backtest_sensitivity(fig_dir):
    print("--> Generating Fig 5: Backtest Friction Sensitivity Chart...")
    tables_dir = project_root / 'research' / 'tables'
    df = pd.read_csv(tables_dir / 'backtest_results.csv')

    cost_summary = df.groupby('transaction_cost_pct').agg({
        'total_return_%': 'mean',
        'sharpe_ratio': 'mean'
    }).reset_index()

    fig, ax1 = plt.subplots(figsize=(7.5, 4.2))

    fee_labels = [f"{f*100:.2f}%" for f in cost_summary['transaction_cost_pct']]
    x = np.arange(len(fee_labels))
    width = 0.35

    ax1.set_ylabel('Simulated Net Return (%)', color='#1f77b4', weight='bold')
    bars1 = ax1.bar(x - width/2, cost_summary['total_return_%'], width, color='#1f77b4', edgecolor='black', lw=0.8, label='Net Return (%)')
    ax1.set_ylim(0, 26)
    ax1.tick_params(axis='y', labelcolor='#1f77b4')
    ax1.grid(axis='y', linestyle=':', alpha=0.5)

    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h + 0.6, f"{h:+.2f}%", ha='center', va='bottom', fontsize=8.5, weight='bold')

    ax2 = ax1.twinx()
    ax2.set_ylabel('Annualized Sharpe Ratio', color='#2ca02c', weight='bold')
    bars2 = ax2.bar(x + width/2, cost_summary['sharpe_ratio'], width, color='#2ca02c', edgecolor='black', lw=0.8, label='Sharpe Ratio')
    ax2.set_ylim(0, 2.0)
    ax2.tick_params(axis='y', labelcolor='#2ca02c')

    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., h + 0.04, f"{h:.3f}", ha='center', va='bottom', fontsize=8.5, weight='bold')

    ax1.set_xticks(x)
    labels = [
        "Friction: 0.05%\n(Institutional Tier)",
        "Friction: 0.10%\n(Standard Delivery)",
        "Friction: 0.20%\n(Conservative Tier)"
    ]
    ax1.set_xticklabels(labels, weight='semibold', fontsize=8.5)
    plt.title('Fig. 5. Impact of Multi-Tier Transaction Friction on Net Return and Sharpe Efficiency', pad=12, weight='bold')
    plt.tight_layout()
    out_path = fig_dir / 'fig5_backtest_friction.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out_path}")

def main():
    fig_dir = ensure_fig_dir()
    print(f"Generating 5 publication figures in {fig_dir}...")
    fig1_architecture(fig_dir)
    fig2_model_comparison(fig_dir)
    fig3_feature_ablation(fig_dir)
    fig4_walk_forward(fig_dir)
    fig5_backtest_sensitivity(fig_dir)
    print("All 5 publication-grade figures successfully generated at 300 DPI!")

if __name__ == '__main__':
    main()
