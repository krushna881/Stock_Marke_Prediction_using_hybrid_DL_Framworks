import urllib.request
import urllib.parse
import json

base_url = "http://127.0.0.1:8000"

def get(endpoint):
    url = f"{base_url}{endpoint}"
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode('utf-8'))

def post(endpoint, data):
    url = f"{base_url}{endpoint}"
    req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode('utf-8'))

print("=== STARTING STOCKPRED AI LIVE SYSTEM VERIFICATION ===")

# 1. Test Static UI index.html
print("\n[1] Testing Static UI Web Page...")
with urllib.request.urlopen(f"{base_url}/") as resp:
    html = resp.read().decode('utf-8')
    assert "QuantDesk" in html or "StockPred" in html, "Terminal branding missing from index.html"
    assert "Technical Dossier" in html or "Viva Dossier" in html, "Viva Guide missing from index.html"
    print("[OK] Static UI loaded (Status 200). Brand verified. Technical Dossier & Viva Guide confirmed.")

# 2. Test /api/overview
print("\n[2] Testing GET /api/overview...")
ov = get("/api/overview")
assert "nifty_status" in ov, "nifty_status missing"
assert "top_signals" in ov, "top_signals missing"
print(f"[OK] NIFTY Index: {ov['nifty_status']['index']} @ {ov['nifty_status']['price']} ({ov['nifty_status']['change_24h_%']}%) - {ov['nifty_status']['regime']}")
print(f"[OK] Top signals loaded: {len(ov['top_signals'])} stocks (Top: {ov['top_signals'][0]['symbol']} - {ov['top_signals'][0]['prediction']})")

# 3. Test /api/recommendations for 4 strategies
print("\n[3] Testing GET /api/recommendations across all 4 strategies...")
for strat in ["Hybrid AI", "Momentum", "Trend Following", "Mean Reversion"]:
    recs = get(f"/api/recommendations?strategy={urllib.parse.quote(strat)}")
    assert "stocks" in recs and len(recs['stocks']) > 0, f"No stocks for {strat}"
    top = recs['stocks'][0]
    required_keys = ['symbol', 'price', 'prediction', 'expected_return_%', 'accuracy_%', 'confidence_%', 'win_rate_%', 'sharpe_ratio', 'risk_reward', 'max_drawdown_%']
    for k in required_keys:
        assert k in top, f"Key {k} missing from recommendation"
    print(f"[OK] Strategy '{strat}': {len(recs['stocks'])} stocks ranked. Top stock: {top['symbol']} (Price: INR {top['price']}, Return: {top['expected_return_%']}%, Sharpe: {top['sharpe_ratio']})")

# 4. Test /api/create-portfolio
print("\n[4] Testing POST /api/create-portfolio...")
port_payload = {"strategy": "Hybrid AI", "num_stocks": 3, "investment_amount": 500000.0}
port = post("/api/create-portfolio", port_payload)
assert "portfolio_allocations" in port, "portfolio_allocations missing"
assert "portfolio_backtest" in port, "portfolio_backtest missing"
pb = port['portfolio_backtest']
alloc_summary = [a['symbol'] + " (INR " + str(a['amount_invested']) + ")" for a in port['portfolio_allocations']]
print(f"[OK] Portfolio Allocations: {alloc_summary}")
print(f"[OK] Portfolio Backtest: Initial INR {pb['initial_capital']}, Final INR {pb['final_capital']}, Net Profit INR {pb['net_profit']} ({pb['total_return_%']}%), Sharpe {pb['sharpe_ratio']}, MaxDD {pb['max_drawdown_%']}%")

# 5. Test /api/stock-prediction
print("\n[5] Testing POST /api/stock-prediction...")
pred_payload = {"symbol": "RELIANCE", "model": "Hybrid Deep Learning Model"}
pred = post("/api/stock-prediction", pred_payload)
assert "prediction" in pred, "prediction missing"
assert "curve_data" in pred, "curve_data missing"
print(f"[OK] RELIANCE Prediction: {pred['prediction']} (Expected Return: {pred['expected_return_%']}%, Confidence: {pred['confidence_%']}%)")
print(f"[OK] Technical Factors: RSI={pred['technical_indicators']['rsi_14']}, MACD={pred['technical_indicators']['macd']}, EMA21=INR {pred['technical_indicators']['ema_21']}")

# 6. Test /api/model-comparison
print("\n[6] Testing GET /api/model-comparison...")
comp = get("/api/model-comparison?symbol=RELIANCE&train_ratio=0.8")
assert "comparison_table" in comp, "comparison_table missing"
assert len(comp['comparison_table']) == 7, f"Expected 7 models, got {len(comp['comparison_table'])}"
assert "winner" in comp, "winner missing"
assert "why_selected_model" in comp, "why_selected_model missing"
print(f"[OK] 7 Models Evaluated: {[m['model_name'] for m in comp['comparison_table']]}")
print(f"[OK] Objective Winner: {comp['winner']['model_name']} (Composite Score: {comp['winner']['composite_score']})")
print(f"[OK] Winner Headline: {comp['why_selected_model']['headline']}")
print(f"[OK] Winner Rationale: {comp['why_selected_model']['summary']}")

# 7. Test /api/backtest
print("\n[7] Testing POST /api/backtest...")
bt_payload = {"symbol": "RELIANCE", "initial_capital": 500000.0, "transaction_cost_pct": 0.001, "holding_days": 15, "threshold": 0.50}
bt = post("/api/backtest", bt_payload)
assert "equity_curve" in bt, "equity_curve missing"
assert "trade_log" in bt, "trade_log missing"
print(f"[OK] Backtest Results: Initial INR {bt['initial_capital']}, Final INR {bt['final_capital']}, Net Profit INR {bt['net_profit']} ({bt['total_return_%']}%), Win Rate: {bt['win_rate_%']}%, Sharpe: {bt['sharpe_ratio']}, Trades: {bt['total_trades']}")

print("\n=======================================================")
print("ALL VERIFICATION CHECKS PASSED PERFECTLY (100% OPERATIONAL)")
print("=======================================================")
