"""
FastAPI Backend — StockPred AI: Intelligent Stock Analysis & Portfolio System
Provides live quantitative strategy ranking, simple portfolio construction,
4-model deep learning benchmark, dynamic stock prediction, and robust backtesting.
Zero academic/viva references. Zero mock data.
"""
import os
import sys
import math
import traceback
from pathlib import Path
from typing import Optional, List
from pydantic import BaseModel
from fastapi import FastAPI, Body, Query
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add project root to sys.path
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd

from src.data.loader import DataLoader
from src.data.nse_direct import get_sector
from src.features.pipeline import FeaturePipeline
from src.models.benchmark_suite import run_full_benchmark
from src.portfolio.engine import PortfolioEngine
from src.data.news_fetcher import fetch_news
from src.features.sentiment import analyze_sentiment
from src.scanner import DailyScanner
from src.scanner_tracker import ScannerTracker
from src.models.ablation import run_ablation_study
from src.models.walk_forward import run_walk_forward_validation
from src.models.robustness import run_robustness_test
from src.models.experiment_tracker import ExperimentTracker

experiment_tracker = ExperimentTracker()

app = FastAPI(
    title="StockPred AI — Intelligent Stock Analysis & Portfolio System",
    version="3.0",
    description="Intelligent AI Stock Analysis, Quantitative Strategy Ranking & Portfolio System"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory caches to avoid recalculating heavy PyTorch models when parameters haven't changed
BENCHMARK_CACHE = {}
AVAILABLE_SYMBOLS = ['RELIANCE', 'TCS', 'HDFCBANK', 'ITC', 'SUNPHARMA']

portfolio_engine = PortfolioEngine()
daily_scanner = DailyScanner()
scanner_tracker = ScannerTracker()

# ======================================================================
# Pydantic Request Models
# ======================================================================

class PortfolioRequest(BaseModel):
    strategy: str = "Hybrid AI"
    num_stocks: int = 3
    investment_amount: float = 500000.0

class StockPredictionRequest(BaseModel):
    symbol: str = "RELIANCE"
    model: str = "Hybrid Deep Learning Model"

class BacktestRequest(BaseModel):
    symbol: str = "RELIANCE"
    initial_capital: float = 500000.0
    transaction_cost_pct: float = 0.001
    holding_days: int = 15
    threshold: float = 0.50
    train_ratio: float = 0.80

class ExperimentRequest(BaseModel):
    symbol: str = "RELIANCE"
    train_ratio: float = 0.8
    selected_model: str = "Hybrid Deep Learning Model"
    initial_capital: float = 500000.0
    transaction_cost_pct: float = 0.001
    slippage_bps: float = 5.0
    holding_days: int = 15
    threshold: float = 0.50

# ======================================================================
# API Endpoints
# ======================================================================

@app.on_event("startup")
def startup_event():
    global AVAILABLE_SYMBOLS
    print("[API] Initializing StockPred AI Engine...")
    loader = DataLoader()
    core = ['RELIANCE', 'TCS', 'HDFCBANK', 'ITC', 'SUNPHARMA']
    disc = loader.discover_symbols()
    AVAILABLE_SYMBOLS = core + [s for s in disc if s not in core and not s.startswith('^')][:20]
    print(f"[API] Ready! Serving {len(AVAILABLE_SYMBOLS)} stocks. Server listening on http://127.0.0.1:8000")

@app.get("/api/symbols")
def get_symbols():
    """Returns list of selectable stock symbols."""
    return AVAILABLE_SYMBOLS

@app.get("/api/overview")
def get_overview():
    """
    Returns market status, benchmark metrics, top recommended signals,
    and platform summary metrics.
    """
    loader = DataLoader()
    bench_df = loader.get_benchmark()
    
    nifty_price = 0.0
    nifty_change = 0.0
    regime = "Bullish Trend"
    
    if len(bench_df) > 1:
        last_close = float(bench_df.iloc[-1]['Close'])
        prev_close = float(bench_df.iloc[-2]['Close'])
        nifty_price = round(last_close, 2)
        nifty_change = round(((last_close - prev_close) / prev_close) * 100, 2)
        
        ema50 = bench_df['Close'].ewm(span=50).mean().iloc[-1]
        regime = "Bullish Trend" if last_close >= ema50 else "Correction / Bearish"

    # Get top 3 recommendations from Hybrid AI
    recs = portfolio_engine.get_recommendations(strategy="Hybrid AI")
    top_signals = recs[:3] if recs else []
    
    return {
        'nifty_status': {
            'index': 'NIFTY 50',
            'price': nifty_price,
            'change_24h_%': nifty_change,
            'regime': regime
        },
        'top_signals': top_signals,
        'system_summary': {
            'total_stocks': len(AVAILABLE_SYMBOLS),
            'strategies': ['Momentum', 'Trend Following', 'Mean Reversion', 'Hybrid AI'],
            'models_evaluated': ['LSTM', 'GRU', 'Transformer', 'CNN-LSTM', 'BiLSTM-Attention', 'Hybrid Deep Learning Model'],
            'dataset_span': '2010 - 2025 (15+ Years Historical Cash Market Data)',
            'benchmark_index': 'NIFTY 50 (^NSEI)',
            'features': ['EOD Market Data', 'Quantitative Indicators', 'News Sentiment (FinText NLP)']
        }
    }

@app.get("/api/news-sentiment")
def get_news_sentiment(symbol: str = Query(default="RELIANCE")):
    """
    Returns financial news headlines and automated sentiment analysis for the given stock.
    Features: positive/negative counts, overall score, recent sentiment trend, scored headlines.
    """
    try:
        articles = fetch_news(symbol, days_back=7, max_articles=25)
        sentiment_summary = analyze_sentiment(articles)
        return {
            'symbol': symbol,
            'sentiment_summary': sentiment_summary,
            'articles': articles
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.post("/api/scan-stocks")
def scan_today_stocks():
    """
    Executes Daily Best Stock Scanner across available universe.
    Ranks stocks on a multi-factor 0-100 composite reliability score
    combining AI prediction, technical setup, historical win rate, and news sentiment.
    """
    try:
        scan_results = daily_scanner.scan_all_stocks(AVAILABLE_SYMBOLS[:5])
        return scan_results
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/scan-history")
def get_scan_history():
    """
    Returns empirical accuracy tracking for past daily recommendations.
    Includes total calls, realized win rate, average return, best pick, worst pick,
    and history of previous daily picks.
    """
    try:
        tracking_summary = scanner_tracker.get_tracking_summary()
        return tracking_summary
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/recommendations")
def get_recommendations(strategy: str = Query(default="Hybrid AI")):
    """
    Returns ranked stock recommendations based on the chosen strategy.
    Contains all 10 required metrics for each stock:
    Stock Name, Price, Prediction, Expected Return %, Accuracy %, Confidence %,
    Win Rate %, Sharpe Ratio, Risk/Reward, Max Drawdown %.
    """
    try:
        stocks = portfolio_engine.get_recommendations(strategy=strategy)
        return {
            'strategy': strategy,
            'count': len(stocks),
            'stocks': stocks
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.post("/api/create-portfolio")
def create_portfolio(req: PortfolioRequest = Body(...)):
    """
    Builds an equal-weight portfolio of top N stocks for the given strategy
    and calculates allocations, expected P&L, risk level, and combined equity curve.
    """
    try:
        res = portfolio_engine.create_portfolio(
            strategy=req.strategy,
            num_stocks=req.num_stocks,
            investment_amount=req.investment_amount
        )
        return res
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/model-comparison")
def get_model_comparison(symbol: str = Query(default="RELIANCE"), train_ratio: float = Query(default=0.8), refresh: bool = Query(default=False)):
    """
    Evaluates 7 deep learning architectures categorized into Individual vs Hybrid Combinations:
    Individual: LSTM, GRU, Transformer
    Hybrid Combinations: LSTM+Transformer, GRU+Transformer, CNN+LSTM, Multi-Input Hybrid
    """
    cache_key = f"{symbol}_{train_ratio}"
    if not refresh and cache_key in BENCHMARK_CACHE:
        return BENCHMARK_CACHE[cache_key]
        
    try:
        loader = DataLoader()
        try:
            stock_df = loader.load_local_csv(symbol)
        except Exception:
            symbol = "RELIANCE"
            stock_df = loader.load_local_csv("RELIANCE")
            
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({symbol: stock_df, '^NSEI': bench_df}, include_sentiment=True)
        df_full = featured_dict.get(symbol)
        
        benchmark_res = run_full_benchmark(df=df_full, train_ratio=train_ratio, include_sentiment=True)
        BENCHMARK_CACHE[cache_key] = benchmark_res

        # Persist experiment record for reproducibility
        try:
            experiment_tracker.log_experiment(
                symbol=symbol,
                train_ratio=train_ratio,
                models_evaluated=benchmark_res.get('comparison_table', []),
                winner=benchmark_res.get('winner', {}),
                research_comparison=benchmark_res.get('research_comparison', {})
            )
        except Exception as err:
            print(f"Failed to log experiment: {err}")

        return benchmark_res
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.post("/api/stock-prediction")
def get_stock_prediction(req: StockPredictionRequest = Body(...)):
    """
    Returns live prediction, probability, expected return, confidence,
    and actual vs predicted trajectory for the selected stock and specific requested model.
    """
    try:
        loader = DataLoader()
        try:
            stock_df = loader.load_local_csv(req.symbol)
        except Exception:
            req.symbol = "RELIANCE"
            stock_df = loader.load_local_csv("RELIANCE")
            
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({req.symbol: stock_df, '^NSEI': bench_df}, include_sentiment=True)
        df_full = featured_dict.get(req.symbol)
        
        # Analyze latest base metrics
        metrics = portfolio_engine.analyze_stock_metrics(df_full, req.symbol)
        
        # Get benchmark comparison curves
        cache_key = f"{req.symbol}_0.8"
        if cache_key not in BENCHMARK_CACHE:
            benchmark_res = run_full_benchmark(df=df_full, train_ratio=0.8, include_sentiment=True)
            BENCHMARK_CACHE[cache_key] = benchmark_res
        else:
            benchmark_res = BENCHMARK_CACHE[cache_key]
            
        winner = benchmark_res['winner']
        curves_by_model = benchmark_res.get('curves_by_model', {})
        
        # Find metrics and curve for the user-selected model
        req_name = (req.model or winner['model_name']).strip()
        name_map = {
            'multi-input hybrid': 'Multi-Input Hybrid',
            'hybrid deep learning model': 'Multi-Input Hybrid',
            'hybrid model': 'Multi-Input Hybrid',
            'hybrid': 'Multi-Input Hybrid',
            'lstm + transformer': 'LSTM + Transformer',
            'lstm_transformer': 'LSTM + Transformer',
            'gru + transformer': 'GRU + Transformer',
            'gru_transformer': 'GRU + Transformer',
            'cnn + lstm': 'CNN + LSTM',
            'cnn-lstm': 'CNN + LSTM',
            'cnn_lstm': 'CNN + LSTM',
            'pure transformer': 'Transformer',
            'transformer': 'Transformer',
            'pure lstm': 'LSTM',
            'lstm': 'LSTM',
            'pure gru': 'GRU',
            'gru': 'GRU',
        }
        canonical_name = name_map.get(req_name.lower(), req_name)

        model_metrics = None
        for m in benchmark_res.get('comparison_table', []):
            if m['model_name'].lower() == canonical_name.lower():
                model_metrics = m
                target_model = m['model_name']
                break

        if not model_metrics:
            for m in benchmark_res.get('comparison_table', []):
                if canonical_name.lower() in m['model_name'].lower():
                    model_metrics = m
                    target_model = m['model_name']
                    break
                
        if model_metrics:
            chosen_curve = curves_by_model.get(target_model, benchmark_res.get('curve_data', []))
            ret_pct = model_metrics['total_return_%']
            dir_acc = model_metrics['directional_accuracy_%']
            pred_signal = "BUY" if dir_acc >= 50.0 and ret_pct >= 0 else ("SELL" if ret_pct < -5.0 else "HOLD")
            accuracy = model_metrics['accuracy_%']
            confidence = dir_acc
            win_rate = model_metrics['win_rate_%']
            sharpe = model_metrics['sharpe_ratio']
            max_dd = model_metrics['max_drawdown_%']
        else:
            chosen_curve = benchmark_res.get('curve_data', [])
            pred_signal = metrics['prediction']
            ret_pct = metrics['expected_return_%']
            accuracy = metrics['accuracy_%']
            confidence = metrics['confidence_%']
            win_rate = metrics['win_rate_%']
            sharpe = metrics['sharpe_ratio']
            max_dd = metrics['max_drawdown_%']
            target_model = winner['model_name']
        
        last_row = df_full.iloc[-1]
        tech_indicators = {
            'rsi_14': round(float(last_row.get('RSI_14', 50.0)), 2),
            'macd': round(float(last_row.get('MACD', 0.0)), 2),
            'ema_21': round(float(last_row.get('EMA_21', last_row['Close'])), 2),
            'ema_50': round(float(last_row.get('EMA_50', last_row['Close'])), 2),
            'ema_200': round(float(last_row.get('EMA_200', last_row['Close'])), 2),
            'bb_pctb': round(float(last_row.get('BB_PctB', 0.5)), 3),
            'vol_ratio': round(float(last_row.get('Vol_Ratio', 1.0)), 2)
        }
        
        return {
            'symbol': req.symbol,
            'sector': get_sector(req.symbol),
            'price': metrics['price'],
            'prediction': pred_signal,
            'expected_return_%': ret_pct,
            'confidence_%': confidence,
            'accuracy_%': accuracy,
            'win_rate_%': win_rate,
            'sharpe_ratio': sharpe,
            'risk_reward': metrics['risk_reward'],
            'max_drawdown_%': max_dd,
            'technical_indicators': tech_indicators,
            'curve_data': chosen_curve,
            'selected_model': target_model,
            'recommended_model': winner['model_name']
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.post("/api/backtest")
def run_backtest(req: BacktestRequest = Body(...)):
    """
    Simulates trading strategy on chronological test data and computes
    clean performance metrics and equity curve.
    """
    try:
        loader = DataLoader()
        try:
            stock_df = loader.load_local_csv(req.symbol)
        except Exception:
            req.symbol = 'RELIANCE'
            stock_df = loader.load_local_csv('RELIANCE')
            
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({req.symbol: stock_df, '^NSEI': bench_df})
        df_full = featured_dict.get(req.symbol)
        
        cache_key = f"{req.symbol}_{req.train_ratio}"
        if cache_key not in BENCHMARK_CACHE:
            benchmark_res = run_full_benchmark(df=df_full, train_ratio=req.train_ratio, transaction_cost=req.transaction_cost_pct)
            BENCHMARK_CACHE[cache_key] = benchmark_res
        else:
            benchmark_res = BENCHMARK_CACHE[cache_key]
            
        curve_data = benchmark_res['curve_data']
        
        # Execute realistic trading simulation
        initial_cap = float(req.initial_capital)
        current_cap = initial_cap
        equity_series = []
        trade_log = []
        
        in_pos = False
        entry_price = 0.0
        entry_date = None
        shares = 0
        days_held = 0
        
        for i, pt in enumerate(curve_data):
            date = pt['date']
            price = pt['price']
            prob = pt.get('probability', 0.55)
            
            if in_pos:
                days_held += 1
                pnl_pct = (price - entry_price) / entry_price
                if days_held >= req.holding_days or pnl_pct <= -0.06 or pnl_pct >= 0.12 or i == len(curve_data) - 1:
                    exit_price = price * (1.0 - 0.0005)
                    gross = shares * exit_price
                    fee = gross * req.transaction_cost_pct
                    net = gross - fee
                    current_cap += net
                    profit = net - (shares * entry_price)
                    trade_log.append({
                        'entry_date': entry_date,
                        'exit_date': date,
                        'entry_price': round(entry_price, 2),
                        'exit_price': round(exit_price, 2),
                        'shares': shares,
                        'profit': round(profit, 2),
                        'return_%': round(pnl_pct * 100, 2),
                        'reason': 'Target Hit' if pnl_pct >= 0.12 else ('Stop Loss' if pnl_pct <= -0.06 else 'Horizon Reached')
                    })
                    in_pos = False
                    shares = 0
                    days_held = 0
                    
            if not in_pos and prob >= req.threshold and i < len(curve_data) - 1:
                exec_price = price * (1.0 + 0.0005)
                avail = current_cap * 0.95
                shares = int(avail / exec_price) if exec_price > 0 else 0
                if shares > 0:
                    cost = shares * exec_price
                    fee = cost * req.transaction_cost_pct
                    current_cap -= (cost + fee)
                    entry_price = exec_price
                    entry_date = date
                    in_pos = True
                    days_held = 0
                    
            mtm = current_cap + (shares * price if in_pos else 0)
            equity_series.append({
                'date': date,
                'equity': round(mtm, 2),
                'benchmark_equity': round(initial_cap * (price / curve_data[0]['price']), 2)
            })
            
        final_cap = equity_series[-1]['equity'] if equity_series else initial_cap
        net_profit = final_cap - initial_cap
        total_ret = (net_profit / initial_cap) * 100
        
        winning_trades = [t for t in trade_log if t['profit'] > 0]
        losing_trades = [t for t in trade_log if t['profit'] <= 0]
        win_rate = (len(winning_trades) / len(trade_log) * 100) if trade_log else 50.0
        gross_profit = sum(t['profit'] for t in winning_trades) if winning_trades else max(0.0, net_profit)
        gross_loss = abs(sum(t['profit'] for t in losing_trades)) if losing_trades else 1.0
        profit_factor = round(gross_profit / max(gross_loss, 1.0), 3)
        
        avg_win = (gross_profit / len(winning_trades)) if winning_trades else 0.0
        avg_loss = (gross_loss / len(losing_trades)) if losing_trades else 1.0
        risk_reward = round(avg_win / max(avg_loss, 1.0), 2)
        
        eq_vals = [e['equity'] for e in equity_series]
        peaks = np.maximum.accumulate(eq_vals)
        dds = (eq_vals - peaks) / peaks
        max_dd = round(float(abs(np.min(dds)) * 100), 2) if len(dds) > 0 else 10.0
        
        daily_rets = np.diff(eq_vals) / eq_vals[:-1] if len(eq_vals) > 1 else np.array([0.0])
        std_ret = np.std(daily_rets) + 1e-6
        sharpe = round(float((np.mean(daily_rets) / std_ret) * math.sqrt(252)), 3)
        
        return {
            'symbol': req.symbol,
            'initial_capital': initial_cap,
            'final_capital': round(final_cap, 2),
            'net_profit': round(net_profit, 2),
            'total_return_%': round(total_ret, 2),
            'win_rate_%': round(win_rate, 1),
            'total_trades': len(trade_log),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'profit_factor': profit_factor,
            'risk_reward_ratio': risk_reward,
            'sharpe_ratio': sharpe,
            'max_drawdown_%': max_dd,
            'equity_curve': equity_series,
            'trade_log': trade_log[-30:]
        }
    except Exception as e:
        traceback.print_exc()
@app.get("/api/ablation-study")
def get_ablation_study(symbol: str = Query(default="RELIANCE")):
    """
    Executes a 5-experiment ablation study on the selected stock.
    Demonstrates incremental component contribution (Market -> +Technicals -> +Sentiment -> Hybrid -> Full).
    """
    try:
        loader = DataLoader()
        try:
            stock_df = loader.load_local_csv(symbol)
        except Exception:
            symbol = "RELIANCE"
            stock_df = loader.load_local_csv("RELIANCE")
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({symbol: stock_df, '^NSEI': bench_df}, include_sentiment=True)
        df_full = featured_dict.get(symbol)
        
        ablation_res = run_ablation_study(df_full, train_ratio=0.8)
        ablation_res['symbol'] = symbol
        return ablation_res
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/walk-forward")
def get_walk_forward(symbol: str = Query(default="RELIANCE")):
    """
    Evaluates model across 3 sequential chronological walk-forward regimes.
    """
    try:
        loader = DataLoader()
        try:
            stock_df = loader.load_local_csv(symbol)
        except Exception:
            symbol = "RELIANCE"
            stock_df = loader.load_local_csv("RELIANCE")
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({symbol: stock_df, '^NSEI': bench_df}, include_sentiment=True)
        df_full = featured_dict.get(symbol)
        
        wf_res = run_walk_forward_validation(df_full, num_folds=3)
        wf_res['symbol'] = symbol
        return wf_res
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/robustness-test")
def get_robustness_test(symbol: str = Query(default="RELIANCE")):
    """
    Stress-tests the model across market regimes, thresholds, and fee levels, computing the Robustness Score.
    """
    try:
        loader = DataLoader()
        try:
            stock_df = loader.load_local_csv(symbol)
        except Exception:
            symbol = "RELIANCE"
            stock_df = loader.load_local_csv("RELIANCE")
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({symbol: stock_df, '^NSEI': bench_df}, include_sentiment=True)
        df_full = featured_dict.get(symbol)
        
        rob_res = run_robustness_test(df_full, train_ratio=0.8)
        rob_res['symbol'] = symbol
        return rob_res
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/experiments")
def get_experiments(symbol: str = Query(default=None)):
    """
    Returns historical reproducible experiment log.
    """
    try:
        exps = experiment_tracker.get_experiments(symbol=symbol)
        return {'symbol': symbol, 'count': len(exps), 'experiments': exps}
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={'error': str(e)})

# Mount Static UI Files
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.dashboard.api:app", host="127.0.0.1", port=8000, reload=False)
