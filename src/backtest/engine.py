"""
Walk-Forward Backtesting Engine
Realistic portfolio backtester with zero look-ahead bias.
Signal on Day T close -> Execute on Day T+1 open with slippage & costs.
"""
import pandas as pd
import numpy as np
from .costs import calculate_trade_costs, apply_slippage

class BacktestEngine:
    """
    Event-driven chronological backtester.
    Enforces: signal at T close, execute at T+1 open.
    """
    def __init__(self, initial_capital=1000000.0, max_positions=10, 
                 slippage_bps=5.0, stop_loss_pct=0.05):
        self.initial_capital = initial_capital
        self.max_positions = max_positions
        self.slippage_bps = slippage_bps
        self.stop_loss_pct = stop_loss_pct
        self.reset()
        
    def reset(self):
        self.capital = self.initial_capital
        self.positions = {}
        self.trade_log = []
        self.equity_curve = []
        self.daily_returns = []
        
    def run_backtest(self, stock_data: dict, signals: dict, hold_days: int = 5):
        """
        Main backtest loop.
        
        Args:
            stock_data: {symbol: DataFrame with OHLCV indexed by Date}
            signals: {symbol: DataFrame with 'Signal' (1=buy, 0=no), 'Conf' columns indexed by Date}
            hold_days: Default holding period in trading days
        """
        self.reset()
        
        # Get all unique dates across all stocks
        all_dates = set()
        for sym, df in stock_data.items():
            all_dates.update(df.index.tolist())
        all_dates = sorted(all_dates)
        
        prev_equity = self.initial_capital
        
        for i, date in enumerate(all_dates):
            # 1. Check stop losses and holding period exits
            symbols_to_close = []
            for sym, pos in self.positions.items():
                if sym not in stock_data or date not in stock_data[sym].index:
                    continue
                    
                current_price = stock_data[sym].loc[date, 'Close']
                pos['trading_days'] = pos.get('trading_days', 0) + 1
                
                # Stop loss check
                pnl_pct = (current_price - pos['entry_price']) / pos['entry_price']
                if pnl_pct < -self.stop_loss_pct:
                    symbols_to_close.append((sym, 'stop_loss'))
                    continue
                    
                # Holding period exit (strictly trading sessions, not calendar days)
                if pos['trading_days'] >= hold_days:
                    symbols_to_close.append((sym, 'hold_exit'))
                    
            # Execute exits
            for sym, reason in symbols_to_close:
                self._close_position(sym, date, stock_data, reason)
                
            # 2. Process new entry signals (from PREVIOUS day to avoid look-ahead)
            if i > 0:
                prev_date = all_dates[i-1]
                candidates = []
                
                for sym in signals:
                    if sym in self.positions:
                        continue
                    if sym not in signals or prev_date not in signals[sym].index:
                        continue
                        
                    sig_row = signals[sym].loc[prev_date]
                    if sig_row.get('Signal', 0) == 1:
                        conf = sig_row.get('Conf', 0.5)
                        candidates.append((sym, conf))
                        
                # Rank by confidence, take top available slots
                candidates.sort(key=lambda x: x[1], reverse=True)
                available_slots = self.max_positions - len(self.positions)
                
                for sym, conf in candidates[:available_slots]:
                    if sym in stock_data and date in stock_data[sym].index:
                        self._open_position(sym, date, stock_data, conf)
                        
            # 3. Calculate daily portfolio equity
            daily_equity = self.capital
            for sym, pos in self.positions.items():
                if sym in stock_data and date in stock_data[sym].index:
                    mtm = stock_data[sym].loc[date, 'Close'] * pos['shares']
                    daily_equity += mtm
                    
            self.equity_curve.append({'Date': date, 'Equity': daily_equity})
            
            daily_ret = (daily_equity - prev_equity) / prev_equity if prev_equity > 0 else 0
            self.daily_returns.append(daily_ret)
            prev_equity = daily_equity
            
        # Close any remaining positions at last date
        last_date = all_dates[-1] if all_dates else None
        if last_date:
            for sym in list(self.positions.keys()):
                self._close_position(sym, last_date, stock_data, 'end_of_test')
                
        eq_df = pd.DataFrame(self.equity_curve)
        if len(eq_df) > 0:
            eq_df.set_index('Date', inplace=True)
        trade_df = pd.DataFrame(self.trade_log)
        
        return eq_df, trade_df
        
    def _open_position(self, symbol, date, stock_data, confidence):
        """Opens a new long position."""
        price = stock_data[symbol].loc[date, 'Open']  # Execute at open
        exec_price = apply_slippage(price, is_buy=True, slippage_bps=self.slippage_bps)
        
        # Size: equal weight of available capital
        available = self.capital * 0.95  # Keep 5% cash buffer
        alloc = available / max(self.max_positions - len(self.positions), 1)
        shares = int(alloc / exec_price) if exec_price > 0 else 0
        
        if shares <= 0:
            return
            
        trade_val = shares * exec_price
        cost = calculate_trade_costs(trade_val, is_buy=True)
        
        self.capital -= (trade_val + cost)
        self.positions[symbol] = {
            'shares': shares,
            'entry_price': exec_price,
            'entry_date': date,
            'entry_cost': cost,
            'confidence': confidence,
            'trading_days': 0
        }
        
    def _close_position(self, symbol, date, stock_data, reason):
        """Closes an existing position."""
        if symbol not in self.positions:
            return
        if symbol not in stock_data or date not in stock_data[symbol].index:
            return
            
        pos = self.positions[symbol]
        price = stock_data[symbol].loc[date, 'Close']
        exec_price = apply_slippage(price, is_buy=False, slippage_bps=self.slippage_bps)
        
        trade_val = exec_price * pos['shares']
        cost = calculate_trade_costs(trade_val, is_buy=False)
        
        self.capital += trade_val - cost
        
        profit = (exec_price - pos['entry_price']) * pos['shares'] - pos['entry_cost'] - cost
        ret_pct = profit / (pos['entry_price'] * pos['shares']) if pos['entry_price'] * pos['shares'] > 0 else 0
        
        self.trade_log.append({
            'Symbol': symbol,
            'Entry_Date': str(pos['entry_date'].date()) if hasattr(pos['entry_date'], 'date') else str(pos['entry_date']),
            'Exit_Date': str(date.date()) if hasattr(date, 'date') else str(date),
            'Entry_Price': round(pos['entry_price'], 2),
            'Exit_Price': round(exec_price, 2),
            'Shares': pos['shares'],
            'Profit': round(profit, 2),
            'Ret_%': round(ret_pct, 4),
            'Reason': reason
        })
        
        del self.positions[symbol]

def run_quick_backtest(stock_data: dict, featured_data: dict, 
                       initial_capital=1000000, hold_days=15, max_positions=5):
    """
    Edge-driven backtest: strictly trades validated statistical edges
    (e.g., P_BBSqueeze + Trend confirmation) with institutional holding horizons.
    """
    signals = {}
    
    for sym, df in featured_data.items():
        if sym == '^NSEI':
            continue
        sig_df = pd.DataFrame(index=df.index)
        
        # Validated statistical edge: Bollinger Squeeze Breakout or Bullish Engulfing in Uptrend
        buy_signal = pd.Series(0, index=df.index)
        
        if 'P_BBSqueeze' in df.columns and 'Mkt_Bull' in df.columns:
            # High-conviction squeeze breakout in bull market
            buy_signal = buy_signal | ((df['P_BBSqueeze'] == 1) & (df['Mkt_Bull'] == 1))
            
        if 'P_RS_Leader' in df.columns:
            # Relative strength outperformance
            buy_signal = buy_signal | (df['P_RS_Leader'] == 1)
            
        sig_df['Signal'] = buy_signal.astype(int)
        
        # Calculate confidence based on trend alignment and volume
        conf = pd.Series(0.5, index=df.index)
        if 'Vol_Ratio' in df.columns:
            conf = conf + (df['Vol_Ratio'].clip(1.0, 3.0) - 1.0) * 0.15
        if 'Dist_EMA_21' in df.columns:
            conf = conf + (df['Dist_EMA_21'] > 0).astype(float) * 0.15
        sig_df['Conf'] = conf.clip(0.5, 0.95)
        
        signals[sym] = sig_df
    
    engine = BacktestEngine(initial_capital=initial_capital, max_positions=max_positions, 
                            stop_loss_pct=0.06, slippage_bps=5.0)
    eq_curve, trade_log = engine.run_backtest(stock_data, signals, hold_days=hold_days)
    
    return eq_curve, trade_log
