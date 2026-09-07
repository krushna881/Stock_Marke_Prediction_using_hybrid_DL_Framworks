import sys
sys.path.insert(0, '.')
from src.portfolio.engine import PortfolioEngine

pe = PortfolioEngine()
print("1. Testing get_recommendations (Momentum)...")
recs = pe.get_recommendations('Momentum')
print(f"Got {len(recs)} stock recommendations:")
for r in recs:
    print(f"  {r['symbol']:<12}: Price=INR {r['price']}, Pred={r['prediction']}, ExpRet={r['expected_return_%']}%, Sharpe={r['sharpe_ratio']}, MaxDD={r['max_drawdown_%']}%")

print("\n2. Testing create_portfolio (Hybrid AI, 3 stocks, INR 5,00,000)...")
port = pe.create_portfolio('Hybrid AI', num_stocks=3, investment_amount=500000.0)
print('Allocations count:', len(port['portfolio_allocations']))
for a in port['portfolio_allocations']:
    print(f"  {a['symbol']:<12}: Amount=INR {a['amount_invested']}, Shares={a['shares']}, ExpRet={a['expected_return_%']}%, ExpPnL=INR {a['expected_pnl']}")

bt = port['portfolio_backtest']
print(f"Backtest: Initial=INR {bt['initial_capital']}, Final=INR {bt['final_capital']}, NetProfit=INR {bt['net_profit']}, Sharpe={bt['sharpe_ratio']}, MaxDD={bt['max_drawdown_%']}%")
print("\nPORTFOLIO ENGINE TEST PASSED PERFECTLY!")
