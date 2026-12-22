import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dashboard.api import (
    get_symbols,
    get_overview,
    get_stock_prediction,
    get_model_comparison,
    run_backtest,
    get_news_sentiment,
    StockPredictionRequest,
    BacktestRequest
)

def run_tests():
    print("=== TEST 1: SYMBOLS & OVERVIEW ===")
    symbols = get_symbols()
    print(f"Symbols ({len(symbols)}): {symbols}")
    
    overview = get_overview()
    print(f"Overview: NIFTY Regime={overview['nifty_status']['regime']}, Price={overview['nifty_status']['price']}")

    print("\n=== TEST 2: FAST STOCK PREDICTION (ALL 5 STOCKS) ===")
    stocks = ['RELIANCE', 'TCS', 'HDFCBANK', 'ITC', 'SUNPHARMA']
    for s in stocks:
        t0 = time.perf_counter()
        req = StockPredictionRequest(symbol=s, model="Multi-Input Hybrid")
        res = get_stock_prediction(req)
        dur = (time.perf_counter() - t0) * 1000
        timings = res.get("performance_timings", {})
        total_timing = timings.get("total_elapsed_ms", 0)
        pred = res.get("prediction")
        exp_ret = res.get("expected_return_%")
        conf = res.get("confidence_%")
        print(f"  [{s:<10}] Direct Latency: {dur:6.1f}ms | Pipeline: {total_timing:5.1f}ms | Pred: {pred:<4} | ExpRet: {exp_ret:+5.2f}% | Conf: {conf:4.1f}%")

    print("\n=== TEST 3: DIFFERENT MODEL SELECTION (RELIANCE) ===")
    test_models = ["LSTM", "GRU", "Transformer", "LSTM + Transformer", "CNN + LSTM", "Multi-Input Hybrid"]
    for m in test_models:
        t0 = time.perf_counter()
        req = StockPredictionRequest(symbol="RELIANCE", model=m)
        res = get_stock_prediction(req)
        dur = (time.perf_counter() - t0) * 1000
        print(f"  [{m:<22}] Latency: {dur:5.1f}ms | Pred: {res.get('prediction'):<4} | Ret: {res.get('expected_return_%'):+5.2f}% | Selected: {res.get('selected_model')}")

    print("\n=== TEST 4: MODEL COMPARISON (PERSISTENT BENCHMARK CACHE) ===")
    for s in stocks:
        t0 = time.perf_counter()
        res = get_model_comparison(symbol=s, train_ratio=0.8, refresh=False)
        dur = (time.perf_counter() - t0) * 1000
        winner = res.get("winner", {}).get("model_name")
        print(f"  [{s:<10}] Latency: {dur:5.1f}ms | Winner: {winner}")

    print("\n=== TEST 5: STRATEGY BACKTEST ===")
    t0 = time.perf_counter()
    bt_req = BacktestRequest(
        symbol="RELIANCE",
        initial_capital=500000,
        transaction_cost_pct=0.001,
        holding_days=15,
        threshold=0.5
    )
    bt = run_backtest(bt_req)
    dur = (time.perf_counter() - t0) * 1000
    print(f"  Backtest RELIANCE | Latency: {dur:5.1f}ms | Net PnL: INR {bt.get('net_profit')} | Sharpe: {bt.get('sharpe_ratio')} | Bars: {bt.get('simulation_bars')}")

    print("\n=== TEST 6: NEWS SENTIMENT ===")
    t0 = time.perf_counter()
    sent = get_news_sentiment(symbol="RELIANCE")
    dur = (time.perf_counter() - t0) * 1000
    summary = sent.get('sentiment_summary', {})
    print(f"  News Sentiment RELIANCE | Latency: {dur:5.1f}ms | Trend: {summary.get('recent_trend')} ({summary.get('overall_score')})")

    print("\n=== ALL INTEGRATION TESTS COMPLETED SUCCESSFULLY! ===")

def test_fast_integration():
    run_tests()

if __name__ == "__main__":
    run_tests()
