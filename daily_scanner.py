"""
NSE Cash Market - Daily Trading Scanner & Order Planner
Run this script every evening after 3:45 PM IST to get tomorrow morning's exact trade plan.
"""
import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure root in path
project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.loader import DataLoader
from src.data.nse_direct import get_sector
from src.features.pipeline import FeaturePipeline
from src.explainability.explainer import generate_signal_explanation

def run_daily_scan(total_capital: float = 500000.0, max_positions: int = 5, stop_loss_pct: float = 0.06):
    print("=" * 75)
    print("      NSE CASH MARKET - DAILY TRADING SCANNER & ORDER PLANNER")
    print("=" * 75)
    
    loader = DataLoader()
    universe = loader.discover_symbols() + ['^NSEI']
    
    print("\n[1] Loading latest market data...")
    data_dict = loader.load_universe(universe)
    
    print("[2] Analyzing market regime and 43 technical factors...")
    pipeline = FeaturePipeline()
    featured = pipeline.run(data_dict)
    
    # 1. Market Regime Check
    bench_df = data_dict.get('^NSEI')
    is_bull = False
    bench_price = 0
    if bench_df is not None and len(bench_df) > 0:
        bench_price = bench_df['Close'].iloc[-1]
        ema200 = bench_df['Close'].ewm(span=200, adjust=False).mean().iloc[-1]
        is_bull = bench_price > ema200
        regime_str = "BULLISH (NIFTY > 200 EMA)" if is_bull else "BEARISH / CAUTION (NIFTY < 200 EMA)"
    else:
        regime_str = "UNKNOWN"
        
    print(f"\n  Market Status: {regime_str}")
    print(f"  NIFTY 50 Level: {bench_price:,.2f}")
    
    if not is_bull:
        print("\n  [!] CAUTION: Market is below its 200-day trendline.")
        print("      Quantitative Rule: Preserve capital. No new aggressive long positions.")
        print("=" * 75)
        return

    # 2. Scan for High-Conviction Signals
    print("\n[3] Scanning for high-probability setups (Bollinger Squeeze + Relative Strength)...")
    
    candidates = []
    slot_capital = (total_capital * 0.95) / max_positions  # 5% cash buffer
    
    for sym, df in featured.items():
        if sym == '^NSEI' or len(df) < 50:
            continue
            
        last = df.iloc[-1]
        close = last['Close']
        
        # Check validated edge conditions
        is_squeeze = last.get('P_BBSqueeze', 0) == 1
        is_rs_leader = last.get('P_RS_Leader', 0) == 1
        is_breakout = last.get('P_MomBreakout', 0) == 1
        
        if is_squeeze or is_rs_leader or (is_breakout and last.get('RSI_14', 50) < 68):
            conf = 50
            if is_squeeze: conf += 25
            if is_rs_leader: conf += 20
            if last.get('Vol_Ratio', 1.0) > 1.3: conf += 15
            conf = min(95, conf)
            
            # Position sizing
            shares = int(slot_capital / close) if close > 0 else 0
            if shares > 0:
                cost = shares * close
                sl = close * (1 - stop_loss_pct)
                target = close * 1.12  # 12% target (2:1 risk/reward vs 6% SL)
                reason = generate_signal_explanation(last)
                
                candidates.append({
                    'symbol': sym,
                    'sector': get_sector(sym),
                    'price': close,
                    'conf': conf,
                    'shares': shares,
                    'trade_val': cost,
                    'stop_loss': sl,
                    'target': target,
                    'reason': reason
                })
                
    candidates.sort(key=lambda x: -x['conf'])
    
    if not candidates:
        print("\n  [i] No high-conviction setups triggered today.")
        print("      Action for Tomorrow: Keep capital in cash/liquid funds. Wait for high-edge setups.")
    else:
        print(f"\n  Found {len(candidates)} actionable setups for tomorrow:")
        print(f"  Allocating up to INR {slot_capital:,.2f} per position (Max {max_positions} positions):\n")
        print(f"  {'Symbol':<12} {'Sector':<14} {'Price':>10} {'Action':<6} {'Shares':>7} {'Alloc (INR)':>12} {'StopLoss':>10} {'Target':>10} {'Conf':>5}")
        print("  " + "-" * 88)
        
        for c in candidates[:max_positions]:
            print(f"  {c['symbol']:<12} {c['sector']:<14} {c['price']:>10.2f} {'BUY':<6} {c['shares']:>7d} {c['trade_val']:>12,.2f} {c['stop_loss']:>10.2f} {c['target']:>10.2f} {c['conf']:>4d}%")
            print(f"    -> Signal Driver: {c['reason']}\n")
            
        print("  EXACT EXECUTION INSTRUCTIONS FOR TOMORROW:")
        print("  1. Place Delivery BUY order around 9:15 - 9:30 AM IST (after market open).")
        print(f"  2. Immediately set a GTT (Good-Till-Triggered) Stop-Loss at the listed StopLoss price.")
        print("  3. Maximum holding duration: 15 to 20 trading days unless stopped out or target hit.")
        
    print("=" * 75)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Daily NSE Trading Scanner")
    parser.add_argument("--capital", type=float, default=500000.0, help="Total Trading Capital in INR (default: 5,00,000)")
    parser.add_argument("--positions", type=int, default=5, help="Maximum concurrent positions (default: 5)")
    args = parser.parse_args()
    
    run_daily_scan(total_capital=args.capital, max_positions=args.positions)
