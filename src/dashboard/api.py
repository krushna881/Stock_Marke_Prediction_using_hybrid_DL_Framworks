"""
FastAPI Backend — StockPred AI: Intelligent Stock Analysis & Portfolio System
Provides live quantitative strategy ranking, simple portfolio construction,
4-model deep learning benchmark, dynamic stock prediction, and robust backtesting.
Zero academic/viva references. Zero mock data.
"""
import os
import sys
import math
import time
import logging
from pathlib import Path
from typing import Optional, List
from pydantic import BaseModel, Field
from fastapi import FastAPI, Body, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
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
from src.models.reliability import run_multi_seed_evaluation, evaluate_classical_baselines
from src.portfolio.engine import PortfolioEngine
from src.data.news_fetcher import fetch_news
from src.features.sentiment import analyze_sentiment
from src.scanner import DailyScanner
from src.scanner_tracker import ScannerTracker
from src.models.ablation import run_ablation_study
from src.models.walk_forward import run_walk_forward_validation
from src.models.robustness import run_robustness_test
from src.models.experiment_tracker import ExperimentTracker
from src.models.model_manager import (
    load_persistent_benchmark_cache,
    get_cached_benchmark,
    save_benchmark_cache,
    get_or_load_model,
    run_fast_inference
)
from src.safety import (
    EXECUTION_MODE,
    LiveTradingDisabledError,
    assert_simulation_only,
    get_safety_metadata,
    check_data_freshness,
)

logger = logging.getLogger("StockPred.API")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [API] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

experiment_tracker = ExperimentTracker()

app = FastAPI(
    title="StockPred AI — Intelligent Stock Analysis & Portfolio System",
    version="3.1",
    description="Research & Paper-Trading Quantitative Stock Analysis Platform (SIMULATION_ONLY)"
)

_allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")
_ALLOWED_ORIGINS = [o.strip() for o in _allowed_origins_env.split(",") if o.strip()]

app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

AVAILABLE_SYMBOLS = ['RELIANCE', 'TCS', 'HDFCBANK', 'ITC', 'SUNPHARMA']
_FRESHNESS_CACHE: Optional[dict] = None

portfolio_engine = PortfolioEngine()
daily_scanner = DailyScanner()
scanner_tracker = ScannerTracker()

# ======================================================================
# Pydantic Request Models with Strict Bounds
# ======================================================================

class PortfolioRequest(BaseModel):
    strategy: str = "Hybrid AI"
    num_stocks: int = Field(default=3, ge=1, le=20)
    investment_amount: float = Field(default=500000.0, gt=0.0, le=1e10)

class StockPredictionRequest(BaseModel):
    symbol: str = Field(default="RELIANCE", min_length=1, max_length=32)
    model: str = "Hybrid Deep Learning Model"

class BacktestRequest(BaseModel):
    symbol: str = Field(default="RELIANCE", min_length=1, max_length=32)
    initial_capital: float = Field(default=500000.0, gt=0.0, le=1e10)
    transaction_cost_pct: float = Field(default=0.001, ge=0.0, le=0.05)
    holding_days: int = Field(default=15, ge=1, le=90)
    threshold: float = Field(default=0.50, ge=0.05, le=0.95)
    train_ratio: float = Field(default=0.80, ge=0.50, le=0.90)

class ExperimentRequest(BaseModel):
    symbol: str = "RELIANCE"
    train_ratio: float = Field(default=0.8, ge=0.50, le=0.90)
    selected_model: str = "Hybrid Deep Learning Model"
    initial_capital: float = Field(default=500000.0, gt=0.0)
    transaction_cost_pct: float = Field(default=0.001, ge=0.0, le=0.05)
    slippage_bps: float = Field(default=5.0, ge=0.0, le=200.0)
    holding_days: int = Field(default=15, ge=1, le=90)
    threshold: float = Field(default=0.50, ge=0.05, le=0.95)

def _load_symbol_strict(loader: DataLoader, symbol: str):
    """Validates and loads stock OHLCV CSV, raising clean 404 if absent instead of silently masking."""
    clean_sym = (symbol or "").strip().upper()
    if not clean_sym:
        raise HTTPException(status_code=400, detail="Symbol must not be empty.")
    try:
        return clean_sym, loader.load_local_csv(clean_sym)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Symbol '{clean_sym}' not found in local NSE dataset. Available core: {AVAILABLE_SYMBOLS[:10]}",
        )

# ======================================================================
# API Endpoints
# ======================================================================

@app.on_event("startup")
def startup_event():
    global AVAILABLE_SYMBOLS, _FRESHNESS_CACHE
    logger.info("Initializing StockPred AI Engine (%s)...", EXECUTION_MODE)
    loader = DataLoader()
    core = ['RELIANCE', 'TCS', 'HDFCBANK', 'ITC', 'SUNPHARMA']
    disc = loader.discover_symbols()
    AVAILABLE_SYMBOLS = core + [s for s in disc if s not in core and not s.startswith('^')][:20]
    
    # Preload persistent benchmark cache from disk
    cached_count = load_persistent_benchmark_cache()
    
    # Preload and warm up PyTorch models for the core universe
    warmed = 0
    for s in core:
        for mk in ['hybrid', 'lstm', 'gru', 'transformer', 'lstm_transformer', 'gru_transformer', 'cnn_lstm']:
            try:
                if get_or_load_model(s, mk) is not None:
                    warmed += 1
            except Exception as exc:
                logger.warning("Warmup error for %s (%s): %s", s, mk, exc)

    _FRESHNESS_CACHE = check_data_freshness(loader, core + ['^NSEI'])
    logger.info(
        "Ready! Serving %d stocks (%d cached benchmarks, %d warmed checkpoints, freshness=%s).",
        len(AVAILABLE_SYMBOLS), cached_count, warmed, _FRESHNESS_CACHE.get('freshness_status')
    )

@app.get("/api/health")
def get_health():
    """
    Deployment readiness endpoint: reports execution safety lock, model warmup,
    and EOD market data freshness status.
    """
    loader = DataLoader()
    freshness = _FRESHNESS_CACHE or check_data_freshness(loader)
    return {
        "status": "ok",
        "safety": get_safety_metadata(),
        "data_freshness": freshness,
        "core_symbols": ['RELIANCE', 'TCS', 'HDFCBANK', 'ITC', 'SUNPHARMA'],
        "total_discovered_symbols": len(AVAILABLE_SYMBOLS),
    }

@app.post("/api/execute-order")
def blocked_live_execution():
    """
    Explicit safety barrier: live real-money broker dispatch is permanently blocked.
    """
    try:
        assert_simulation_only("api_execute_order")
    except LiveTradingDisabledError as exc:
        return JSONResponse(
            status_code=403,
            content={"error": str(exc), "safety": get_safety_metadata()},
        )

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
    freshness = _FRESHNESS_CACHE or check_data_freshness(loader, ['RELIANCE', 'TCS', 'HDFCBANK', 'ITC', 'SUNPHARMA', '^NSEI'])
    
    return {
        'nifty_status': {
            'index': 'NIFTY 50',
            'price': nifty_price,
            'change_24h_%': nifty_change,
            'regime': regime
        },
        'top_signals': top_signals,
        'data_freshness': {
            'is_stale': freshness.get('is_stale', True),
            'latest_bar_date': freshness.get('latest_bar_date'),
            'freshness_status': freshness.get('freshness_status'),
            'warning': freshness.get('warning'),
        },
        'safety': get_safety_metadata(),
        'system_summary': {
            'total_stocks': len(AVAILABLE_SYMBOLS),
            'strategies': ['Momentum', 'Trend Following', 'Mean Reversion', 'Hybrid AI'],
            'models_evaluated': ['LSTM', 'GRU', 'Transformer', 'CNN-LSTM', 'LSTM+Transformer', 'GRU+Transformer', 'Multi-Input Hybrid'],
            'dataset_span': f"2010 - {str(freshness.get('latest_bar_date') or '2025')[:4]} (NSE Historical Cash Market Data)",
            'benchmark_index': 'NIFTY 50 (^NSEI)',
            'features': ['EOD Market Data', 'Quantitative Indicators', 'News Sentiment (Point-in-Time RSS)']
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
def get_model_comparison(
    symbol: str = Query(default="RELIANCE"),
    train_ratio: float = Query(default=0.8, ge=0.5, le=0.9),
    refresh: bool = Query(default=False),
):
    """
    Evaluates 7 deep learning architectures categorized into Individual vs Hybrid Combinations:
    Individual: LSTM, GRU, Transformer
    Hybrid Combinations: LSTM+Transformer, GRU+Transformer, CNN+LSTM, Multi-Input Hybrid
    """
    clean_sym = (symbol or "RELIANCE").strip().upper()
    if not refresh:
        cached = get_cached_benchmark(clean_sym, train_ratio)
        if cached is not None:
            return cached
        
    try:
        loader = DataLoader()
        clean_sym, stock_df = _load_symbol_strict(loader, clean_sym)
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({clean_sym: stock_df, '^NSEI': bench_df}, include_sentiment=False)
        df_full = featured_dict.get(clean_sym)
        
        benchmark_res = run_full_benchmark(df=df_full, train_ratio=train_ratio, include_sentiment=False, symbol=clean_sym)
        save_benchmark_cache(clean_sym, train_ratio, benchmark_res)

        try:
            experiment_tracker.log_experiment(
                symbol=clean_sym,
                train_ratio=train_ratio,
                models_evaluated=benchmark_res.get('comparison_table', []),
                winner=benchmark_res.get('winner', {}),
                research_comparison=benchmark_res.get('research_comparison', {})
            )
        except Exception as err:
            logger.warning("Failed to log experiment: %s", err)

        return benchmark_res
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in get_model_comparison for %s", symbol)
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.post("/api/stock-prediction")
def get_stock_prediction(req: StockPredictionRequest = Body(...)):
    """
    Returns live prediction, probability, expected return, confidence,
    and actual vs predicted trajectory for the selected stock and specific requested model.
    Optimized with pre-loaded in-memory PyTorch models and instant benchmark caching.
    """
    try:
        loader = DataLoader()
        clean_sym, stock_df = _load_symbol_strict(loader, req.symbol)
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({clean_sym: stock_df, '^NSEI': bench_df}, include_sentiment=True)
        df_full = featured_dict.get(clean_sym)
        if df_full is None or len(df_full) < 50:
            raise HTTPException(status_code=422, detail=f"Insufficient valid rows after feature engineering for '{clean_sym}'.")
        
        metrics = portfolio_engine.analyze_stock_metrics(df_full, clean_sym)
        
        # Retrieve benchmark comparison results from fast persistent cache
        benchmark_res = get_cached_benchmark(clean_sym, 0.8)
        if benchmark_res is None:
            benchmark_res = run_full_benchmark(df=df_full, train_ratio=0.8, include_sentiment=False, symbol=clean_sym)
            save_benchmark_cache(clean_sym, 0.8, benchmark_res)
            
        winner = benchmark_res['winner']
        curves_by_model = benchmark_res.get('curves_by_model', {})
        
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
        target_model = winner['model_name']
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
                
        # Run genuine PyTorch forward-pass inference for the selected architecture
        live_pred, timings = run_fast_inference(clean_sym, df_full, requested_model=target_model)
        if live_pred is None:
            # Train & persist missing architecture checkpoint once (fast fallback if cache was incomplete)
            benchmark_res = run_full_benchmark(df=df_full, train_ratio=0.8, include_sentiment=False, symbol=clean_sym)
            save_benchmark_cache(clean_sym, 0.8, benchmark_res)
            live_pred, timings = run_fast_inference(clean_sym, df_full, requested_model=target_model)

        if model_metrics:
            chosen_curve = curves_by_model.get(target_model, benchmark_res.get('curve_data', []))
            accuracy = model_metrics['accuracy_%']
            win_rate = model_metrics['win_rate_%']
            sharpe = model_metrics['sharpe_ratio']
            max_dd = model_metrics['max_drawdown_%']
            if live_pred is not None:
                ret_pct = live_pred['expected_return_%']
                pred_signal = live_pred['prediction']
                confidence = live_pred['confidence_%']
                inference_source = 'checkpoint_live'
            else:
                ret_pct = metrics['expected_return_%']
                pred_signal = metrics['prediction']
                confidence = metrics['confidence_%']
                inference_source = 'heuristic_fallback'
        else:
            chosen_curve = benchmark_res.get('curve_data', [])
            pred_signal = live_pred['prediction'] if live_pred else metrics['prediction']
            ret_pct = live_pred['expected_return_%'] if live_pred else metrics['expected_return_%']
            accuracy = metrics['accuracy_%']
            confidence = live_pred['confidence_%'] if live_pred else metrics['confidence_%']
            win_rate = metrics['win_rate_%']
            sharpe = metrics['sharpe_ratio']
            max_dd = metrics['max_drawdown_%']
            inference_source = 'checkpoint_live' if live_pred else 'heuristic_fallback'
        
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
        
        last_bar_date = str(df_full.index[-1].date()) if hasattr(df_full.index[-1], 'date') else str(df_full.index[-1])
        freshness = _FRESHNESS_CACHE or check_data_freshness(loader, [clean_sym])
        is_stale_data = bool(freshness.get('is_stale', True))

        return {
            'symbol': clean_sym,
            'sector': get_sector(clean_sym),
            'price': metrics['price'],
            'last_bar_date': last_bar_date,
            'prediction_scope': 'HISTORICAL_ARCHIVE_SIMULATION' if is_stale_data else 'LATEST_EOD_CLOSE',
            'data_freshness': {
                'is_stale': is_stale_data,
                'latest_bar_date': last_bar_date,
                'freshness_status': freshness.get('freshness_status'),
                'warning': freshness.get('warning'),
            },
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
            'recommended_model': winner['model_name'],
            'inference_source': inference_source,
            'performance_timings': timings,
            'safety': get_safety_metadata(),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in get_stock_prediction for %s", req.symbol)
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/stock-prediction")
def get_stock_prediction_query(
    symbol: str = Query(default="RELIANCE"),
    model: str = Query(default="Multi-Input Hybrid"),
):
    """GET query convenience wrapper around /api/stock-prediction."""
    return get_stock_prediction(StockPredictionRequest(symbol=symbol, model=model))

@app.post("/api/backtest")
def run_backtest(req: BacktestRequest = Body(...)):
    """
    Simulates trading strategy on unstrided daily chronological out-of-sample data
    with realistic slippage, brokerage/delivery fees, -6% stop-loss, +12% take-profit,
    and trading-session holding horizon.
    """
    try:
        loader = DataLoader()
        clean_sym, stock_df = _load_symbol_strict(loader, req.symbol)
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({clean_sym: stock_df, '^NSEI': bench_df})
        df_full = featured_dict.get(clean_sym)
        
        benchmark_res = get_cached_benchmark(clean_sym, req.train_ratio)
        if benchmark_res is None or 'daily_test_series' not in benchmark_res:
            benchmark_res = run_full_benchmark(df=df_full, train_ratio=req.train_ratio, transaction_cost=req.transaction_cost_pct, include_sentiment=False, symbol=clean_sym)
            save_benchmark_cache(clean_sym, req.train_ratio, benchmark_res)
            
        daily_series = benchmark_res.get('daily_test_series') or benchmark_res['curve_data']
        
        initial_cap = float(req.initial_capital)
        current_cap = initial_cap
        equity_series = []
        trade_log = []
        
        in_pos = False
        entry_price = 0.0
        entry_date = None
        shares = 0
        days_held = 0
        base_price = float(daily_series[0]['price']) if daily_series else 1.0
        
        for i, pt in enumerate(daily_series):
            date = pt['date']
            price = float(pt['price'])
            prob = float(pt.get('probability', 0.5))
            
            if in_pos:
                days_held += 1
                pnl_pct = (price - entry_price) / entry_price
                if days_held >= req.holding_days or pnl_pct <= -0.06 or pnl_pct >= 0.12 or i == len(daily_series) - 1:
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
                        'return_%': round(((exit_price - entry_price) / entry_price) * 100, 2),
                        'reason': 'Target Hit' if pnl_pct >= 0.12 else ('Stop Loss' if pnl_pct <= -0.06 else ('End of Test' if i == len(daily_series) - 1 else 'Horizon Reached'))
                    })
                    in_pos = False
                    shares = 0
                    days_held = 0
                    
            if not in_pos and prob >= req.threshold and i < len(daily_series) - 1:
                exec_price = price * (1.0 + 0.0005)
                avail = current_cap * 0.95
                shares = int(avail / exec_price) if exec_price > 0 else 0
                if shares > 0:
                    cost = shares * exec_price
                    fee = cost * req.transaction_cost_pct
                    if (cost + fee) > current_cap:
                        shares = int((current_cap * 0.95) / (exec_price * (1.0 + req.transaction_cost_pct)))
                        cost = shares * exec_price
                        fee = cost * req.transaction_cost_pct
                    if shares > 0:
                        current_cap -= (cost + fee)
                        entry_price = exec_price
                        entry_date = date
                        in_pos = True
                        days_held = 0
                    
            mtm = current_cap + (shares * price if in_pos else 0.0)
            equity_series.append({
                'date': date,
                'equity': round(mtm, 2),
                'benchmark_equity': round(initial_cap * (price / max(base_price, 1e-6)), 2)
            })
            
        final_cap = equity_series[-1]['equity'] if equity_series else initial_cap
        net_profit = final_cap - initial_cap
        total_ret = (net_profit / initial_cap) * 100
        
        winning_trades = [t for t in trade_log if t['profit'] > 0]
        losing_trades = [t for t in trade_log if t['profit'] <= 0]
        win_rate = (len(winning_trades) / len(trade_log) * 100) if trade_log else 0.0
        gross_profit = sum(t['profit'] for t in winning_trades) if winning_trades else 0.0
        gross_loss = abs(sum(t['profit'] for t in losing_trades)) if losing_trades else 0.0
        profit_factor = round(gross_profit / max(gross_loss, 1.0), 3)
        
        avg_win = (gross_profit / len(winning_trades)) if winning_trades else 0.0
        avg_loss = (gross_loss / len(losing_trades)) if losing_trades else 1.0
        risk_reward = round(avg_win / max(avg_loss, 1.0), 2)
        
        eq_vals = [e['equity'] for e in equity_series]
        peaks = np.maximum.accumulate(eq_vals)
        dds = (eq_vals - peaks) / peaks
        max_dd = round(float(abs(np.min(dds)) * 100), 2) if len(dds) > 0 else 0.0
        
        daily_rets = np.diff(eq_vals) / np.maximum(eq_vals[:-1], 1e-6) if len(eq_vals) > 1 else np.array([0.0])
        std_ret = float(np.std(daily_rets)) + 1e-6
        sharpe = round(float((np.mean(daily_rets) / std_ret) * math.sqrt(252)), 3)

        # Stride chart serialization only if long (>250 points), after computing exact daily metrics
        eq_stride = max(1, len(equity_series) // 250)
        chart_equity_curve = equity_series[::eq_stride]
        if equity_series and chart_equity_curve[-1] != equity_series[-1]:
            chart_equity_curve.append(equity_series[-1])
        
        return {
            'symbol': clean_sym,
            'simulation_bars': len(daily_series),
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
            'equity_curve': chart_equity_curve,
            'trade_log': trade_log[-30:],
            'safety': get_safety_metadata(),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in run_backtest for %s", req.symbol)
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/backtest")
def run_backtest_query(
    symbol: str = Query(default="RELIANCE"),
    initial_capital: float = Query(default=500000.0, gt=0.0),
    transaction_cost_pct: float = Query(default=0.001, ge=0.0, le=0.05),
    holding_days: int = Query(default=15, ge=1, le=90),
    threshold: float = Query(default=0.50, ge=0.05, le=0.95),
    train_ratio: float = Query(default=0.80, ge=0.50, le=0.90),
):
    """GET query convenience wrapper around /api/backtest."""
    return run_backtest(
        BacktestRequest(
            symbol=symbol,
            initial_capital=initial_capital,
            transaction_cost_pct=transaction_cost_pct,
            holding_days=holding_days,
            threshold=threshold,
            train_ratio=train_ratio,
        )
    )

@app.get("/api/ablation-study")
def get_ablation_study(symbol: str = Query(default="RELIANCE")):
    """
    Executes a 5-experiment ablation study on the selected stock.
    """
    try:
        loader = DataLoader()
        clean_sym, stock_df = _load_symbol_strict(loader, symbol)
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({clean_sym: stock_df, '^NSEI': bench_df}, include_sentiment=False)
        df_full = featured_dict.get(clean_sym)
        
        ablation_res = run_ablation_study(df_full, train_ratio=0.8)
        ablation_res['symbol'] = clean_sym
        return ablation_res
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in get_ablation_study for %s", symbol)
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/walk-forward")
def get_walk_forward(symbol: str = Query(default="RELIANCE")):
    """
    Evaluates model across 3 sequential chronological walk-forward regimes.
    """
    try:
        loader = DataLoader()
        clean_sym, stock_df = _load_symbol_strict(loader, symbol)
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({clean_sym: stock_df, '^NSEI': bench_df}, include_sentiment=False)
        df_full = featured_dict.get(clean_sym)
        
        wf_res = run_walk_forward_validation(df_full, num_folds=3)
        wf_res['symbol'] = clean_sym
        return wf_res
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in get_walk_forward for %s", symbol)
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/robustness-test")
def get_robustness_test(symbol: str = Query(default="RELIANCE")):
    """
    Stress-tests the model across market regimes, thresholds, and fee levels, computing the Robustness Score.
    """
    try:
        loader = DataLoader()
        clean_sym, stock_df = _load_symbol_strict(loader, symbol)
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({clean_sym: stock_df, '^NSEI': bench_df}, include_sentiment=False)
        df_full = featured_dict.get(clean_sym)
        
        rob_res = run_robustness_test(df_full, train_ratio=0.8)
        rob_res['symbol'] = clean_sym
        return rob_res
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in get_robustness_test for %s", symbol)
        return JSONResponse(status_code=500, content={'error': str(e)})

@app.get("/api/reliability-audit")
def get_reliability_audit(symbol: str = Query(default="RELIANCE")):
    """
    Runs multi-seed stability, probability calibration (Brier/ECE), and classical baseline checks.
    """
    try:
        loader = DataLoader()
        clean_sym, stock_df = _load_symbol_strict(loader, symbol)
        bench_df = loader.get_benchmark()
        pipeline = FeaturePipeline()
        featured_dict = pipeline.run({clean_sym: stock_df, '^NSEI': bench_df}, include_sentiment=False)
        df_full = featured_dict.get(clean_sym)
        audit_res = run_multi_seed_evaluation(df_full, seeds=(42, 101, 202))
        audit_res['symbol'] = clean_sym
        audit_res['safety'] = get_safety_metadata()
        return audit_res
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in get_reliability_audit for %s", symbol)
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
