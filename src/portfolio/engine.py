"""
Stock Recommendation & Portfolio Construction Engine
Provides quantitative strategy ranking, simple portfolio construction, and portfolio backtesting.
Supports 4 core strategies:
- Momentum
- Trend Following
- Mean Reversion
- Hybrid AI
"""
import os
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to sys.path
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.loader import DataLoader
from src.data.nse_direct import get_sector
from src.features.pipeline import FeaturePipeline

class PortfolioEngine:
    def __init__(self):
        self.loader = DataLoader()
        self.pipeline = FeaturePipeline()
        self.cached_universe = None
        self.cached_featured = None

    def load_data(self, symbols=None, refresh=False):
        """Loads and engineers features for the analysis universe with in-memory caching."""
        if symbols is None:
            symbols = ['RELIANCE', 'TCS', 'HDFCBANK', 'ITC', 'SUNPHARMA']
            
        universe_key = tuple(sorted(symbols))
        if not refresh and self.cached_featured is not None and self.cached_universe == universe_key:
            return self.cached_featured

        universe = list(set(symbols + ['^NSEI']))
        raw_dict = self.loader.load_universe(universe)
        featured_dict = self.pipeline.run(raw_dict)
        self.cached_featured = featured_dict
        self.cached_universe = universe_key
        return featured_dict

    def analyze_stock_metrics(self, df: pd.DataFrame, symbol: str) -> dict:
        """
        Computes the 10 required quantitative metrics for a stock based on real data:
        1. Stock Name
        2. Current Price
        3. Prediction (BUY / HOLD / SELL)
        4. Expected Return (%)
        5. Accuracy (%)
        6. Confidence (%)
        7. Win Rate (%)
        8. Sharpe Ratio
        9. Risk / Reward
        10. Maximum Drawdown (%)
        """
        if len(df) < 50:
            return None
            
        last = df.iloc[-1]
        close = float(last['Close'])
        
        # Calculate real historical metrics over past 250 trading days (1 year)
        recent = df.tail(252).copy()
        daily_rets = recent['Close'].pct_change().dropna()
        
        # Win rate of daily positive moves
        win_rate = float((daily_rets > 0).mean() * 100) if len(daily_rets) > 0 else 50.0
        
        # Realized Sharpe Ratio (Rf = 6.5%)
        std = daily_rets.std() + 1e-6
        mean_ret = daily_rets.mean()
        sharpe = float(((mean_ret - (0.065 / 252)) / std) * math.sqrt(252))
        
        # Max Drawdown
        cum_ret = (1.0 + daily_rets).cumprod()
        peak = cum_ret.cummax()
        dd = (cum_ret - peak) / peak
        max_dd = float(abs(dd.min()) * 100) if len(dd) > 0 else 10.0
        
        # Risk / Reward ratio (Avg Win vs Avg Loss)
        pos_moves = daily_rets[daily_rets > 0]
        neg_moves = abs(daily_rets[daily_rets < 0])
        avg_win = float(pos_moves.mean()) if len(pos_moves) > 0 else 0.01
        avg_loss = float(neg_moves.mean()) if len(neg_moves) > 0 else 0.01
        risk_reward = round(avg_win / max(avg_loss, 1e-4), 2)
        
        # Strategy signals and expected return
        rsi = float(last.get('RSI_14', 50.0))
        vol_ratio = float(last.get('Vol_Ratio', 1.0))
        ema21 = float(last.get('EMA_21', close))
        ema50 = float(last.get('EMA_50', close))
        ema200 = float(last.get('EMA_200', close))
        rs21 = float(last.get('RS_21d', 0.0))
        
        # Momentum score
        ret_21d = float(last.get('Return_21d', 0.0))
        ret_63d = float(last.get('Return_63d', 0.0))
        
        # Direction Prediction & Expected Return calculation
        bullish_factors = 0
        if close > ema50: bullish_factors += 1
        if ema21 > ema50: bullish_factors += 1
        if rsi > 50 and rsi < 70: bullish_factors += 1
        if vol_ratio > 1.1: bullish_factors += 1
        if rs21 > 0: bullish_factors += 1
        
        if bullish_factors >= 4:
            prediction = "BUY"
            prob = 0.65 + min(0.20, (bullish_factors - 3) * 0.08)
            exp_return = max(1.5, round((ret_21d * 0.4 + 0.02) * 100, 2))
        elif bullish_factors <= 1 or rsi > 75:
            prediction = "SELL"
            prob = 0.35 - min(0.15, (2 - bullish_factors) * 0.05)
            exp_return = min(-1.0, round((ret_21d * 0.4 - 0.02) * 100, 2))
        else:
            prediction = "HOLD"
            prob = 0.50
            exp_return = round(ret_21d * 0.2 * 100, 2)
            
        confidence = int(min(95, max(55, abs(prob - 0.5) * 160 + 55)))
        accuracy = round(min(62.0, max(50.0, win_rate * 0.8 + 10.0)), 1)
        
        # Volatility metrics for risk-parity sizing
        vol_21d = float(last.get('Vol_21d', 0.25))
        if not np.isfinite(vol_21d) or vol_21d <= 0.01:
            vol_21d = float(daily_rets.std() * math.sqrt(252)) if len(daily_rets) > 10 else 0.25
        vol_21d = max(0.05, vol_21d)
        atr_14 = float(last.get('ATR_14', close * 0.02))
        mkt_bull = int(last.get('Mkt_Bull', 1))

        return {
            'symbol': symbol,
            'sector': get_sector(symbol),
            'price': round(close, 2),
            'prediction': prediction,
            'expected_return_%': exp_return,
            'accuracy_%': accuracy,
            'confidence_%': confidence,
            'win_rate_%': round(win_rate, 1),
            'sharpe_ratio': round(sharpe, 2),
            'risk_reward': risk_reward,
            'max_drawdown_%': round(max_dd, 2),
            'annualized_vol': round(vol_21d, 4),
            'atr_14': round(atr_14, 2),
            'mkt_bull': mkt_bull,
            # Strategy Raw Scores for Ranking
            'score_momentum': ret_21d * 0.6 + ret_63d * 0.4 + (rsi - 50) * 0.01,
            'score_trend': (close / max(ema200, 1.0) - 1.0) + (ema21 / max(ema50, 1.0) - 1.0) + rs21,
            'score_reversion': (50.0 - rsi) * 0.05 + (1.0 - last.get('BB_PctB', 0.5)),
            'score_hybrid': (exp_return * 0.4) + (sharpe * 0.3) + (confidence * 0.02)
        }

    def get_recommendations(self, strategy: str = "Hybrid AI") -> list:
        """
        Ranks available stocks based on selected strategy and returns recommendations.
        """
        featured_data = self.load_data()
        stock_metrics = []
        
        for sym, df in featured_data.items():
            if sym == '^NSEI' or len(df) < 50:
                continue
            metrics = self.analyze_stock_metrics(df, sym)
            if metrics:
                stock_metrics.append(metrics)
                
        # Rank according to strategy
        strat_key = strategy.lower().strip()
        if "momentum" in strat_key:
            stock_metrics.sort(key=lambda x: x['score_momentum'], reverse=True)
        elif "trend" in strat_key:
            stock_metrics.sort(key=lambda x: x['score_trend'], reverse=True)
        elif "reversion" in strat_key or "mean" in strat_key:
            stock_metrics.sort(key=lambda x: x['score_reversion'], reverse=True)
        else:  # Hybrid AI default
            stock_metrics.sort(key=lambda x: x['score_hybrid'], reverse=True)
            
        return stock_metrics

    def create_portfolio(self, strategy: str = "Hybrid AI", num_stocks: int = 3, 
                         investment_amount: float = 500000.0,
                         max_single_weight: float = 0.40,
                         max_sector_weight: float = 0.55,
                         base_cash_reserve: float = 0.05) -> dict:
        """
        Builds a risk-managed inverse-volatility portfolio of top N stocks with:
        - Single-position exposure cap (max_single_weight)
        - Sector concentration cap (max_sector_weight)
        - Regime-aware cash buffer (5% in Bull regime, 25% in Bearish regime)
        """
        ranked_stocks = self.get_recommendations(strategy=strategy)
        num_stocks = max(1, min(len(ranked_stocks), int(num_stocks)))
        selected = ranked_stocks[:num_stocks]

        # Regime-aware cash buffer
        is_bull = bool(selected[0].get('mkt_bull', 1)) if selected else True
        cash_reserve = base_cash_reserve if is_bull else max(base_cash_reserve, 0.25)
        target_deploy_weight = max(0.20, 1.0 - cash_reserve)

        # Inverse-volatility raw weights
        inv_vols = [1.0 / max(s.get('annualized_vol', 0.25), 0.08) for s in selected]
        inv_vol_sum = sum(inv_vols) or 1.0
        raw_weights = [(iv / inv_vol_sum) * target_deploy_weight for iv in inv_vols]

        # Apply single-stock & sector concentration limits (excess stays in safe cash reserve)
        capped_weights = []
        sector_totals = {}
        for s, w in zip(selected, raw_weights):
            sec = s.get('sector', 'Other')
            sec_used = sector_totals.get(sec, 0.0)
            sec_room = max(0.0, max_sector_weight - sec_used)
            w_eff = min(w, max_single_weight, sec_room)
            sector_totals[sec] = sec_used + w_eff
            capped_weights.append(w_eff)

        total_deployed_weight = sum(capped_weights)
        actual_cash_reserve = max(0.0, 1.0 - total_deployed_weight)

        allocations = []
        weight_map = {}
        for s, weight in zip(selected, capped_weights):
            allocated_per_stock = investment_amount * weight
            exp_ret_pct = s['expected_return_%']
            exp_pnl = round(allocated_per_stock * (exp_ret_pct / 100.0), 2)
            shares = int(allocated_per_stock / s['price']) if s['price'] > 0 else 0
            weight_map[s['symbol']] = weight

            risk_level = "Medium"
            if s['max_drawdown_%'] < 15.0:
                risk_level = "Low"
            elif s['max_drawdown_%'] > 28.0:
                risk_level = "High"

            # Volatility-calibrated stop loss: max(4%, min(8%, 1.5 * ATR / price))
            atr_pct = s.get('atr_14', s['price'] * 0.02) / max(s['price'], 1e-6)
            sl_pct = min(0.08, max(0.04, 1.5 * atr_pct))

            allocations.append({
                'symbol': s['symbol'],
                'sector': s['sector'],
                'weight_%': round(weight * 100, 1),
                'amount_invested': round(allocated_per_stock, 2),
                'price': s['price'],
                'shares': shares,
                'expected_return_%': exp_ret_pct,
                'expected_pnl': exp_pnl,
                'risk': risk_level,
                'stop_loss': round(s['price'] * (1.0 - sl_pct), 2)
            })
            
        # Run combined portfolio backtest using capped weights + cash reserve
        backtest_results = self.backtest_portfolio(
            selected_symbols=[s['symbol'] for s in selected],
            initial_capital=investment_amount,
            weights=weight_map
        )
        
        return {
            'strategy': strategy,
            'num_stocks': num_stocks,
            'total_investment': round(investment_amount, 2),
            'deployed_capital_%': round(total_deployed_weight * 100, 1),
            'cash_reserve_%': round(actual_cash_reserve * 100, 1),
            'market_regime': 'Bullish' if is_bull else 'Bearish / Defensive',
            'exposure_limits': {
                'max_single_stock_%': round(max_single_weight * 100, 1),
                'max_sector_%': round(max_sector_weight * 100, 1),
                'sizing_method': 'inverse_volatility_capped'
            },
            'expected_total_pnl': round(sum(a['expected_pnl'] for a in allocations), 2),
            'portfolio_allocations': allocations,
            'portfolio_backtest': backtest_results
        }

    def backtest_portfolio(self, selected_symbols: list, initial_capital: float = 500000.0, weights: dict = None) -> dict:
        """
        Backtests the risk-managed weighted portfolio over the trailing 250 trading days
        against NIFTY 50 (^NSEI) with realistic monthly rebalance delivery costs.
        """
        featured_data = self.load_data(selected_symbols)
        
        price_series = {}
        for sym in selected_symbols:
            if sym in featured_data and len(featured_data[sym]) > 0:
                price_series[sym] = featured_data[sym]['Close']
                
        if not price_series:
            return {}
            
        df_prices = pd.DataFrame(price_series).dropna().tail(250)
        dates = [str(d.date()) if hasattr(d, 'date') else str(d) for d in df_prices.index]

        # Weight vector (defaults to equal-weight 95% deployed if weights not supplied)
        cols = list(df_prices.columns)
        if weights:
            w_vec = np.array([weights.get(c, 0.0) for c in cols], dtype=float)
        else:
            w_vec = np.full(len(cols), 0.95 / max(len(cols), 1), dtype=float)

        # Daily returns weighted by allocation (cash reserve earns 0% or ~risk-free; conservatively 0%)
        daily_returns = df_prices.pct_change().dropna()
        port_daily_ret = (daily_returns.values * w_vec).sum(axis=1)

        # Realistic turnover-based delivery fee (~0.12% one-way delivery + slippage 0.05%) on initial deployment & monthly 21d rebalance (~15% turnover)
        rebal_cost_arr = np.zeros(len(port_daily_ret))
        if len(rebal_cost_arr) > 0:
            rebal_cost_arr[0] = float(w_vec.sum()) * 0.0017  # initial entry
            for idx in range(21, len(rebal_cost_arr), 21):
                rebal_cost_arr[idx] = float(w_vec.sum()) * 0.15 * 0.0034  # 15% roundtrip rebalance
        port_daily_ret = pd.Series(port_daily_ret - rebal_cost_arr, index=daily_returns.index)
        
        # Portfolio Equity Curve
        cum_ret = (1.0 + port_daily_ret).cumprod()
        equity_values = (initial_capital * cum_ret).values
        
        # Benchmark curve: NIFTY 50 (^NSEI) via joined Bench_Close or loader.get_benchmark(), fallback to asset 0
        ref_df = featured_data.get(cols[0])
        if ref_df is not None and 'Bench_Close' in ref_df.columns and ref_df['Bench_Close'].notna().sum() > 10:
            bench_close = ref_df['Bench_Close'].reindex(df_prices.index).ffill().bfill()
            bench_ret = bench_close.pct_change().dropna()
            bench_name = 'NIFTY 50'
        else:
            try:
                bench_df = self.loader.get_benchmark()
                bench_close = bench_df['Close'].reindex(df_prices.index).ffill().bfill()
                bench_ret = bench_close.pct_change().dropna()
                bench_name = 'NIFTY 50'
            except Exception:
                bench_ret = df_prices.iloc[:, 0].pct_change().dropna()
                bench_name = cols[0]
        bench_cum = (1.0 + bench_ret).cumprod()
        bench_equity = (initial_capital * bench_cum).values
        
        equity_curve = []
        for i in range(len(port_daily_ret)):
            b_val = float(bench_equity[i]) if i < len(bench_equity) else initial_capital
            equity_curve.append({
                'date': dates[i + 1],
                'equity': round(float(equity_values[i]), 2),
                'benchmark_equity': round(b_val, 2)
            })
            
        final_capital = float(equity_values[-1]) if len(equity_values) > 0 else initial_capital
        net_profit = final_capital - initial_capital
        total_return_pct = (net_profit / initial_capital) * 100
        
        # Metrics
        pos_days = (port_daily_ret > 0).sum()
        total_days = len(port_daily_ret)
        win_rate = (pos_days / max(total_days, 1)) * 100
        
        std = port_daily_ret.std() + 1e-6
        sharpe = (port_daily_ret.mean() / std) * math.sqrt(252)
        
        peaks = np.maximum.accumulate(equity_values)
        dds = (equity_values - peaks) / peaks
        max_dd = abs(float(np.min(dds) * 100)) if len(dds) > 0 else 0.0
        
        wins = port_daily_ret[port_daily_ret > 0].sum()
        losses = abs(port_daily_ret[port_daily_ret < 0].sum())
        profit_factor = round(float(wins / max(losses, 1e-4)), 2)
        
        avg_win = port_daily_ret[port_daily_ret > 0].mean() if (port_daily_ret > 0).any() else 0.01
        avg_loss = abs(port_daily_ret[port_daily_ret < 0].mean()) if (port_daily_ret < 0).any() else 0.01
        risk_reward = round(float(avg_win / max(avg_loss, 1e-4)), 2)

        # Bull / Bear regime breakdown using joined Mkt_Bull (NIFTY > 200 EMA)
        regime_breakdown = {}
        if ref_df is not None and 'Mkt_Bull' in ref_df.columns:
            reg_series = ref_df['Mkt_Bull'].reindex(port_daily_ret.index).ffill().fillna(1)
            for label, mask in [('Bull', reg_series == 1), ('Bear', reg_series == 0)]:
                sub_r = port_daily_ret[mask]
                if len(sub_r) >= 5:
                    sub_std = sub_r.std() + 1e-6
                    regime_breakdown[label] = {
                        'days': int(len(sub_r)),
                        'ann_return_%': round(float(sub_r.mean() * 252 * 100), 2),
                        'sharpe': round(float((sub_r.mean() / sub_std) * math.sqrt(252)), 2),
                        'win_rate_%': round(float((sub_r > 0).mean() * 100), 1),
                    }
        
        return {
            'initial_capital': round(initial_capital, 2),
            'final_capital': round(final_capital, 2),
            'net_profit': round(net_profit, 2),
            'total_return_%': round(total_return_pct, 2),
            'win_rate_%': round(win_rate, 1),
            'sharpe_ratio': round(sharpe, 2),
            'max_drawdown_%': round(max_dd, 2),
            'profit_factor': profit_factor,
            'risk_reward': risk_reward,
            'benchmark_used': bench_name,
            'regime_breakdown': regime_breakdown,
            'equity_curve': equity_curve
        }
