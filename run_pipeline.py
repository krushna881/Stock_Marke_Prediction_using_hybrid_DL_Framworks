"""
NSE Quant Research Pipeline - Full Run
Downloads data, engineers features, discovers edges, runs backtest, and starts dashboard.
"""
import os
import sys
import datetime

def run():
    print("=" * 70)
    print("  NSE INDIA CASH MARKET - QUANTITATIVE RESEARCH PIPELINE v2.0")
    print("=" * 70)
    
    # =====================================================================
    # Stage 1: Data Loading
    # =====================================================================
    print("\n[STAGE 1/5] Loading NSE Cash Market Data...")
    print("-" * 50)
    
    from src.data.loader import DataLoader
    from src.data.nse_direct import get_sector, NSEDirectDownloader
    
    loader = DataLoader()
    
    # Discover all available symbols
    all_symbols = loader.discover_symbols()
    universe = all_symbols + ['^NSEI']
    
    print(f"  Discovered {len(all_symbols)} stock symbols")
    data_dict = loader.load_universe(universe)
    
    # Print summary
    stock_count = len([s for s in data_dict if s != '^NSEI'])
    print(f"  Successfully loaded: {stock_count} stocks + NIFTY 50 benchmark")
    
    if '^NSEI' in data_dict:
        bench = data_dict['^NSEI']
        print(f"  Benchmark (NIFTY 50): {len(bench)} trading days ({bench.index[0].date()} to {bench.index[-1].date()})")
    
    valid_stocks = [s for s, df in data_dict.items() if s != '^NSEI' and len(df) > 0]
    print(f"  Valid stock series: {len(valid_stocks)} stocks")
    print("\n  Sample Liquid Stocks in Universe:")
    for sym in valid_stocks[:10]:
        df = data_dict[sym]
        start_d = df.index[0].date() if len(df) > 0 else 'N/A'
        end_d = df.index[-1].date() if len(df) > 0 else 'N/A'
        print(f"  - {sym:<12s}: {len(df):5d} trading days ({start_d} to {end_d}) | Sector: {get_sector(sym)}")
    if len(valid_stocks) > 10:
        print(f"  ... and {len(valid_stocks) - 10} additional NSE cash-market equities loaded.")
    
    # =====================================================================
    # Stage 2: Feature Engineering
    # =====================================================================
    print(f"\n[STAGE 2/5] Feature Engineering & Market Regime Detection...")
    print("-" * 50)
    
    from src.features.pipeline import FeaturePipeline
    
    pipeline = FeaturePipeline()
    featured_data = pipeline.run(data_dict)
    
    total_features = 0
    for sym, df in featured_data.items():
        n_features = len([c for c in df.columns if c not in ['Open', 'High', 'Low', 'Close', 'Volume', 'Date']])
        total_features = max(total_features, n_features)
        
    print(f"  Engineered {total_features} features per stock")
    print(f"  Processed {len(featured_data)} stocks through pipeline")
    
    # =====================================================================
    # Stage 3: Edge Discovery
    # =====================================================================
    print(f"\n[STAGE 3/5] Edge Discovery & Statistical Testing...")
    print("-" * 50)
    
    from src.edges.discovery import EdgeDiscoverySystem
    from src.edges.ranker import calculate_edge_score
    
    discovery = EdgeDiscoverySystem()
    edge_stats = discovery.discover_edges(featured_data)
    ranked_edges = calculate_edge_score(edge_stats)
    
    print(f"\n  Top Discovered Edges (Ranked by Edge Score):")
    print(f"  {'Pattern':<20s} {'Horizon':>7s} {'Occur':>6s} {'WinRate':>8s} {'Return':>8s} {'Sharpe':>7s} {'P-val':>7s} {'Score':>6s}")
    print(f"  {'-'*73}")
    
    for _, row in ranked_edges.head(10).iterrows():
        print(f"  {row['pattern']:<20s} {int(row['horizon']):>5d}d {int(row['total_n']):>6d} "
              f"{row['avg_win_rate']*100:>7.1f}% {row['avg_mean_ret']*100:>7.3f}% "
              f"{row['avg_sharpe']:>7.3f} {row['median_p_value']:>7.4f} {row['Edge_Score']:>6.1f}")
    
    # =====================================================================
    # Stage 4: Backtest
    # =====================================================================
    print(f"\n[STAGE 4/5] Walk-Forward Backtesting...")
    print("-" * 50)
    
    from src.backtest.engine import run_quick_backtest
    from src.backtest.metrics import calculate_metrics
    from src.backtest.robustness import sub_period_analysis
    
    bt_stocks = {k: v for k, v in data_dict.items() if k in featured_data}
    eq_curve, trade_log = run_quick_backtest(bt_stocks, featured_data, 
                                              initial_capital=1000000, hold_days=5, max_positions=5)
    
    if len(eq_curve) > 0:
        metrics = calculate_metrics(eq_curve, trade_log, 1000000.0)
        
        print(f"\n  === BACKTEST RESULTS ===")
        print(f"  Initial Capital:    INR {metrics.get('Initial_Capital', 0):>14,.2f}")
        print(f"  Final Capital:      INR {metrics.get('Final_Capital', 0):>14,.2f}")
        print(f"  Net Profit:         INR {metrics.get('Net_Profit', 0):>14,.2f}")
        print(f"  Total Return:        {metrics.get('Total_Return_%', 0):>12.2f}%")
        print(f"  CAGR:                {metrics.get('CAGR_%', 0):>12.2f}%")
        print(f"  Sharpe Ratio:        {metrics.get('Sharpe_Ratio', 0):>12.3f}")
        print(f"  Sortino Ratio:       {metrics.get('Sortino_Ratio', 0):>12.3f}")
        print(f"  Calmar Ratio:        {metrics.get('Calmar_Ratio', 0):>12.3f}")
        print(f"  Max Drawdown:        {metrics.get('Max_Drawdown_%', 0):>12.2f}%")
        print(f"  Max DD Duration:     {metrics.get('Max_DD_Duration_Days', 0):>10d} days")
        print(f"  Volatility:          {metrics.get('Volatility_%', 0):>12.2f}%")
        print(f"  Total Trades:        {metrics.get('Total_Trades', 0):>12d}")
        print(f"  Win Rate:            {metrics.get('Win_Rate_%', 0):>12.1f}%")
        print(f"  Profit Factor:       {metrics.get('Profit_Factor', 0):>12.3f}")
        print(f"  Expectancy:         INR {metrics.get('Expectancy', 0):>14,.2f}")
        print(f"  Avg Win:            INR {metrics.get('Avg_Win', 0):>14,.2f}")
        print(f"  Avg Loss:           INR {metrics.get('Avg_Loss', 0):>14,.2f}")
        
        # Sub-period analysis
        periods = sub_period_analysis(eq_curve)
        if periods:
            print(f"\n  === SUB-PERIOD ANALYSIS ===")
            print(f"  {'Period':<8s} {'Return':>8s} {'Vol':>7s} {'Sharpe':>7s} {'MaxDD':>8s}")
            print(f"  {'-'*40}")
            for p in periods:
                print(f"  {p['period']:<8s} {p['return_%']:>7.1f}% {p['volatility_%']:>6.1f}% {p['sharpe']:>7.3f} {p['max_dd_%']:>7.1f}%")
    else:
        print("  WARNING: No backtest results generated")
    
    # =====================================================================
    # Stage 5: Save & Report
    # =====================================================================
    print(f"\n[STAGE 5/5] Saving Experiment & Starting Dashboard...")
    print("-" * 50)
    
    from src.experiments.tracker import ExperimentTracker
    
    tracker = ExperimentTracker()
    if len(eq_curve) > 0:
        tracker.log_run(
            model_name='Composite_Edge_Strategy_v2',
            params={
                'stocks': len(bt_stocks),
                'hold_days': 5,
                'max_positions': 5,
                'initial_capital': 1000000,
                'slippage_bps': 5,
                'features': total_features
            },
            metrics=metrics
        )
        print("  Experiment saved to SQLite tracker")
    
    print(f"\n{'=' * 70}")
    print(f"  PIPELINE COMPLETE!")
    print(f"  Stocks: {stock_count} | Features: {total_features} | Edges: {len(ranked_edges)}")
    if len(eq_curve) > 0:
        print(f"  CAGR: {metrics.get('CAGR_%', 0):.2f}% | Sharpe: {metrics.get('Sharpe_Ratio', 0):.3f} | MaxDD: {metrics.get('Max_Drawdown_%', 0):.2f}%")
    print(f"  Launch dashboard: python run_server.py")
    print(f"{'=' * 70}")

if __name__ == '__main__':
    run()
