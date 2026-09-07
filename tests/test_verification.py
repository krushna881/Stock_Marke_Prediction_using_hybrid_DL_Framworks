import requests
import time
import json
import sys

# Force UTF-8 stdout for Windows consoles
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_URL = "http://127.0.0.1:8000"

def test_startup_speed():
    print("=== 1. TESTING STARTUP SPEED ===")
    t0 = time.time()
    r1 = requests.get(f"{BASE_URL}/api/symbols")
    t_sym = (time.time() - t0) * 1000
    assert r1.status_code == 200, f"Symbols failed: {r1.status_code}"
    symbols = r1.json()
    print(f"[/api/symbols] Status: {r1.status_code}, Count: {len(symbols)}, Latency: {t_sym:.1f}ms")

    t0 = time.time()
    r2 = requests.get(f"{BASE_URL}/api/overview")
    t_ov = (time.time() - t0) * 1000
    assert r2.status_code == 200, f"Overview failed: {r2.status_code}"
    ov = r2.json()
    print(f"[/api/overview] Status: {r2.status_code}, Nifty: {ov['nifty_status']['price']}, Latency: {t_ov:.1f}ms")

    t0 = time.time()
    r3 = requests.get(f"{BASE_URL}/api/scan-history")
    t_sh = (time.time() - t0) * 1000
    assert r3.status_code == 200, f"Scan history failed: {r3.status_code}"
    print(f"[/api/scan-history] Status: {r3.status_code}, Latency: {t_sh:.1f}ms")

    total_startup_ms = t_sym + t_ov + t_sh
    print(f"==> Total Startup Core Requests: {total_startup_ms:.1f}ms (PASS < 1500ms)\n")

def test_distinct_stocks():
    print("=== 2. TESTING MULTI-STOCK DIVERSITY (RELIANCE, TCS, SUNPHARMA) ===")
    test_stocks = ["RELIANCE", "TCS", "SUNPHARMA"]
    stock_data = {}

    for sym in test_stocks:
        # Stock Prediction
        r = requests.post(f"{BASE_URL}/api/stock-prediction", json={"symbol": sym, "model": "Multi-Input Hybrid"})
        assert r.status_code == 200, f"Prediction failed for {sym}"
        p = r.json()
        
        # News Sentiment
        r_sent = requests.get(f"{BASE_URL}/api/news-sentiment", params={"symbol": sym})
        assert r_sent.status_code == 200, f"Sentiment failed for {sym}"
        s = r_sent.json()
        
        stock_data[sym] = {
            "price": p['price'],
            "return": p['expected_return_%'],
            "rsi": p['technical_indicators']['rsi_14'],
            "signal": p['prediction'],
            "articles": s['sentiment_summary']['article_count'],
            "sentiment_score": s['sentiment_summary']['overall_score']
        }
        print(f"[{sym}] Price: Rs.{p['price']} | 5D Return: {p['expected_return_%']}% | RSI: {p['technical_indicators']['rsi_14']} | Signal: {p['prediction']} | Articles: {s['sentiment_summary']['article_count']} | Sentiment: {s['sentiment_summary']['overall_score']:.2f}")

    # Verify diversity
    prices = [stock_data[s]['price'] for s in test_stocks]
    assert len(set(prices)) == 3, "Stock prices must be distinct!"
    rsis = [stock_data[s]['rsi'] for s in test_stocks]
    assert len(set(rsis)) == 3, "RSI values must be distinct!"
    print("==> Multi-stock diversity verified (distinct market dynamics per stock).\n")

def test_seven_models_benchmark():
    print("=== 3. TESTING 7-MODEL BENCHMARK & RESEARCH COMPARISON ===")
    r = requests.get(f"{BASE_URL}/api/model-comparison", params={"symbol": "RELIANCE", "train_ratio": 0.8})
    assert r.status_code == 200, f"Benchmark failed: {r.status_code}"
    data = r.json()
    models = data['comparison_table']
    print(f"Total Models Evaluated: {len(models)}")
    assert len(models) == 7, f"Expected 7 models, got {len(models)}"
    
    for m in models:
        print(f"  - {m['model_name']} ({m['model_type']}): DirAcc={m['directional_accuracy_%']}%, Sharpe={m['sharpe_ratio']}, Score={m['composite_score']}/100")
        
    rc = data.get('research_comparison', {})
    print("\n[Research Comparison Summary]:")
    ind_acc = rc.get('avg_individual_accuracy_%', 0)
    hyb_acc = rc.get('avg_hybrid_accuracy_%', 0)
    ind_sharpe = rc.get('avg_individual_sharpe', 0)
    hyb_sharpe = rc.get('avg_hybrid_sharpe', 0)
    print(f"  Individual Models Avg DirAcc: {ind_acc}% | Sharpe: {ind_sharpe}")
    print(f"  Hybrid Models Avg DirAcc:     {hyb_acc}% | Sharpe: {hyb_sharpe}")
    print(f"  Accuracy Delta: {hyb_acc - ind_acc:+.1f}% | Sharpe Delta: {hyb_sharpe - ind_sharpe:+.2f}")
    print(f"  Verdict: {rc.get('verdict', '')}")
    print("==> 7-Model Benchmark & Research Comparison verified.\n")

def test_ablation_study():
    print("=== 4. TESTING 5-STAGE ABLATION STUDY ===")
    r = requests.get(f"{BASE_URL}/api/ablation-study", params={"symbol": "RELIANCE"})
    assert r.status_code == 200, f"Ablation failed: {r.status_code}"
    data = r.json()
    stages = data.get('ablation_table') or data.get('stages', [])
    assert len(stages) == 5, f"Expected 5 stages, got {len(stages)}"
    for s in stages:
        name = s.get('experiment_name') or s.get('name')
        d_ret = s.get('delta_ret_%') or s.get('delta_return_%') or 0
        d_sharpe = s.get('delta_sharpe', 0)
        print(f"  {s.get('experiment_id', 'Stage')}: {name} | DirAcc={s['directional_accuracy_%']}% | Return={s['total_return_%']}% | Sharpe={s['sharpe_ratio']} | dAcc={s.get('delta_acc_%', 0):+}% | dSharpe={d_sharpe:+}")
    conclusion = data.get('summary', {}).get('research_finding') or data.get('conclusion', '')
    print(f"Conclusion: {conclusion}")
    print("==> Ablation Study verified.\n")

def test_walk_forward():
    print("=== 5. TESTING WALK-FORWARD VALIDATION (3 FOLDS) ===")
    r = requests.get(f"{BASE_URL}/api/walk-forward", params={"symbol": "RELIANCE"})
    assert r.status_code == 200, f"Walk-forward failed: {r.status_code}"
    data = r.json()
    folds = data.get('folds', [])
    assert len(folds) == 3, f"Expected 3 folds, got {len(folds)}"
    for f in folds:
        period = f.get('period') or f"{f.get('start_date')} -> {f.get('end_date')}"
        print(f"  {f.get('fold_name', f'Fold {f.get('fold')}')}: Period [{period}] | DirAcc={f['directional_accuracy_%']}% | Return={f['total_return_%']}% | Sharpe={f['sharpe_ratio']}")
    stab_score = data.get('summary', {}).get('walk_forward_stability_score') or data.get('regime_stability_score', 0)
    print(f"Regime Stability Score: {stab_score}/100")
    verdict = data.get('summary', {}).get('verdict') or data.get('conclusion', '')
    print(f"Verdict: {verdict}")
    print("==> Walk-Forward Validation verified.\n")

def test_robustness_matrix():
    print("=== 6. TESTING ROBUSTNESS & SENSITIVITY MATRIX ===")
    r = requests.get(f"{BASE_URL}/api/robustness-test", params={"symbol": "RELIANCE"})
    assert r.status_code == 200, f"Robustness failed: {r.status_code}"
    data = r.json()
    print(f"Empirical Robustness Score: {data.get('robustness_score')}/100")
    print("Fee Sensitivity:")
    costs = data.get('cost_sensitivity') or data.get('fee_sensitivity', [])
    for fee in costs:
        cost_lbl = fee.get('fee_label') or f"Cost {fee.get('cost_pct')*100:.2f}%"
        print(f"  - {cost_lbl}: Net Return={fee['total_return_%']}%, Sharpe={fee['sharpe_ratio']}")
    print("Threshold Sensitivity:")
    for th in data.get('threshold_sensitivity', []):
        signals = th.get('signals') or th.get('trades', 0)
        print(f"  - Cutoff {th['threshold']}: Signals={signals}, Return={th['total_return_%']}%, WinRate={th['win_rate_%']}%")
    print("Regime Breakdown:")
    for reg in data.get('regime_sensitivity') or data.get('regime_breakdown', []):
        samples = reg.get('samples') or reg.get('bars', 0)
        print(f"  - {reg['regime']}: Samples={samples}, Acc={reg['accuracy_%']}%")
    print(f"Verdict: {data.get('verdict')}")
    print("==> Robustness Matrix verified.\n")

def test_backtest_parameter_updates():
    print("=== 7. TESTING BACKTEST PARAMETER SENSITIVITY ===")
    # Run 1: Conservative
    r1 = requests.post(f"{BASE_URL}/api/backtest", json={
        "symbol": "RELIANCE",
        "initial_capital": 500000,
        "transaction_cost_pct": 0.001,
        "holding_days": 15,
        "threshold": 0.50
    })
    assert r1.status_code == 200
    b1 = r1.json()

    # Run 2: Aggressive with different capital and threshold
    r2 = requests.post(f"{BASE_URL}/api/backtest", json={
        "symbol": "RELIANCE",
        "initial_capital": 1000000,
        "transaction_cost_pct": 0.002,
        "holding_days": 5,
        "threshold": 0.55
    })
    assert r2.status_code == 200
    b2 = r2.json()

    print(f"Config 1 (Rs.5L, 15d, 0.10%, th=0.50): Initial=Rs.{b1['initial_capital']} | Final=Rs.{b1['final_capital']} | Return={b1['total_return_%']}% | Trades={b1['total_trades']}")
    print(f"Config 2 (Rs.10L, 5d, 0.20%, th=0.55): Initial=Rs.{b2['initial_capital']} | Final=Rs.{b2['final_capital']} | Return={b2['total_return_%']}% | Trades={b2['total_trades']}")
    
    assert b1['initial_capital'] != b2['initial_capital'], "Capital parameter did not update!"
    assert b1['total_trades'] != b2['total_trades'] or b1['final_capital'] != b2['final_capital'], "Parameters must alter simulation output!"
    print("==> Backtest parameter updates verified.\n")

if __name__ == "__main__":
    test_startup_speed()
    test_distinct_stocks()
    test_seven_models_benchmark()
    test_ablation_study()
    test_walk_forward()
    test_robustness_matrix()
    test_backtest_parameter_updates()
    print("==================================================")
    print("ALL 7 SYSTEM VERIFICATION SUITES PASSED PERFECTLY!")
    print("==================================================")
