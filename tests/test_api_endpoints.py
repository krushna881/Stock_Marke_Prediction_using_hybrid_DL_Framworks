import sys
from pathlib import Path

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dashboard.api import (
    get_symbols,
    get_overview,
    get_recommendations,
    create_portfolio,
    PortfolioRequest,
)


def test_api_endpoints():
    print("1. Calling get_symbols()...")
    symbols = get_symbols()
    assert len(symbols) >= 5
    print("Symbols:", symbols[:5])

    print("\n2. Calling get_overview()...")
    overview = get_overview()
    assert "nifty_status" in overview and "top_signals" in overview
    print("NIFTY Status:", overview["nifty_status"])
    print("Top Signals count:", len(overview["top_signals"]))

    print("\n3. Calling get_recommendations('Hybrid AI')...")
    recs = get_recommendations("Hybrid AI")
    assert recs["count"] > 0 and len(recs["stocks"]) > 0
    print(f"Recommendations count: {recs['count']}")
    s0 = recs["stocks"][0]
    print(
        f"Top stock: {s0['symbol']} | Price: INR {s0['price']} | Pred: {s0['prediction']} | "
        f"Exp Ret: {s0['expected_return_%']}% | Sharpe: {s0['sharpe_ratio']} | MaxDD: {s0['max_drawdown_%']}%"
    )

    print("\n4. Calling create_portfolio()...")
    req = PortfolioRequest(strategy="Hybrid AI", num_stocks=3, investment_amount=500000.0)
    port = create_portfolio(req)
    assert "portfolio_backtest" in port and len(port["portfolio_allocations"]) == 3
    print("Portfolio created successfully!")
    print("Initial INR:", port["portfolio_backtest"]["initial_capital"])
    print("Final INR:", port["portfolio_backtest"]["final_capital"])
    print("Net Profit:", port["portfolio_backtest"]["net_profit"])
    print("Allocations:", [a["symbol"] + f" ({a['weight_%']}%)" for a in port["portfolio_allocations"]])
    print("\nAll direct API function tests passed with flying colors!")


if __name__ == "__main__":
    test_api_endpoints()
