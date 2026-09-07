"""
Comprehensive Institutional Performance & Risk Metrics Calculator
Calculates 30+ professional trading metrics from equity curves and trade logs.
"""
import pandas as pd
import numpy as np

RISK_FREE_RATE = 0.065  # Indian 10y G-Sec yield (~6.5%)

def calculate_metrics(equity_curve: pd.DataFrame, trade_log: pd.DataFrame, 
                      initial_capital: float, benchmark_equity: pd.DataFrame = None) -> dict:
    """
    Calculates comprehensive institutional quant metrics.
    """
    if len(equity_curve) == 0:
        return {'error': 'No equity data'}
        
    equity = equity_curve['Equity']
    final_capital = equity.iloc[-1]
    net_profit = final_capital - initial_capital
    total_ret = net_profit / initial_capital
    
    # Time calculations
    days = (equity.index[-1] - equity.index[0]).days
    years = max(days / 365.25, 0.01)
    
    # CAGR
    cagr = (final_capital / initial_capital) ** (1 / years) - 1
    
    # Daily returns
    daily_rets = equity.pct_change().dropna()
    
    # Volatility (annualized)
    volatility = daily_rets.std() * np.sqrt(252)
    
    # Drawdown analysis
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max
    max_dd = drawdown.min()
    
    # Max drawdown duration
    underwater = drawdown < 0
    if underwater.any():
        groups = (~underwater).cumsum()
        dd_durations = underwater.groupby(groups).sum()
        max_dd_duration = int(dd_durations.max()) if len(dd_durations) > 0 else 0
    else:
        max_dd_duration = 0
    
    # Sharpe Ratio
    excess_daily = daily_rets - (RISK_FREE_RATE / 252)
    sharpe = (excess_daily.mean() / daily_rets.std()) * np.sqrt(252) if daily_rets.std() > 0 else 0
    
    # Sortino Ratio (only downside deviation)
    downside_rets = daily_rets[daily_rets < 0]
    downside_dev = downside_rets.std() * np.sqrt(252) if len(downside_rets) > 0 else 1e-8
    sortino = (cagr - RISK_FREE_RATE) / downside_dev
    
    # Calmar Ratio
    calmar = cagr / abs(max_dd) if abs(max_dd) > 0 else 0
    
    # VaR and CVaR (95%)
    var_95 = daily_rets.quantile(0.05)
    cvar_95 = daily_rets[daily_rets <= var_95].mean() if len(daily_rets[daily_rets <= var_95]) > 0 else var_95
    
    # Monthly returns for stability analysis
    monthly_rets = equity.resample('ME').last().pct_change().dropna()
    positive_months = (monthly_rets > 0).sum()
    total_months = len(monthly_rets)
    
    metrics = {
        'Initial_Capital': round(initial_capital, 2),
        'Final_Capital': round(final_capital, 2),
        'Net_Profit': round(net_profit, 2),
        'Total_Return_%': round(total_ret * 100, 2),
        'CAGR_%': round(cagr * 100, 2),
        'Volatility_%': round(volatility * 100, 2),
        'Sharpe_Ratio': round(sharpe, 3),
        'Sortino_Ratio': round(sortino, 3),
        'Calmar_Ratio': round(calmar, 3),
        'Max_Drawdown_%': round(max_dd * 100, 2),
        'Max_DD_Duration_Days': max_dd_duration,
        'VaR_95_%': round(var_95 * 100, 3),
        'CVaR_95_%': round(cvar_95 * 100, 3),
        'Positive_Months': int(positive_months),
        'Total_Months': int(total_months),
        'Monthly_Win_%': round(positive_months / max(total_months, 1) * 100, 1),
    }
    
    # Trade-level metrics
    if len(trade_log) > 0:
        tl = trade_log.copy()
        wins = tl[tl['Profit'] > 0]
        losses = tl[tl['Profit'] <= 0]
        
        gross_profit = wins['Profit'].sum() if len(wins) > 0 else 0
        gross_loss = abs(losses['Profit'].sum()) if len(losses) > 0 else 0
        
        metrics['Total_Trades'] = len(tl)
        metrics['Winning_Trades'] = len(wins)
        metrics['Losing_Trades'] = len(losses)
        metrics['Win_Rate_%'] = round(len(wins) / len(tl) * 100, 1)
        metrics['Gross_Profit'] = round(gross_profit, 2)
        metrics['Gross_Loss'] = round(gross_loss, 2)
        metrics['Profit_Factor'] = round(gross_profit / max(gross_loss, 1), 3)
        metrics['Avg_Win'] = round(wins['Profit'].mean(), 2) if len(wins) > 0 else 0
        metrics['Avg_Loss'] = round(losses['Profit'].mean(), 2) if len(losses) > 0 else 0
        metrics['Largest_Win'] = round(wins['Profit'].max(), 2) if len(wins) > 0 else 0
        metrics['Largest_Loss'] = round(losses['Profit'].min(), 2) if len(losses) > 0 else 0
        metrics['Expectancy'] = round(tl['Profit'].mean(), 2)
        metrics['Avg_Win_Loss_Ratio'] = round(
            abs(metrics['Avg_Win'] / metrics['Avg_Loss']) if metrics['Avg_Loss'] != 0 else 0, 3
        )
        
        # Holding period
        if 'Entry_Date' in tl.columns and 'Exit_Date' in tl.columns:
            tl['Hold_Days'] = (pd.to_datetime(tl['Exit_Date']) - pd.to_datetime(tl['Entry_Date'])).dt.days
            metrics['Avg_Hold_Days'] = round(tl['Hold_Days'].mean(), 1)
            metrics['Max_Hold_Days'] = int(tl['Hold_Days'].max())
            
        # Return distribution
        if 'Ret_%' in tl.columns:
            metrics['Avg_Trade_Return_%'] = round(tl['Ret_%'].mean() * 100, 3)
            metrics['Median_Trade_Return_%'] = round(tl['Ret_%'].median() * 100, 3)
            
    # Benchmark comparison
    if benchmark_equity is not None and len(benchmark_equity) > 0:
        bench_ret = (benchmark_equity.iloc[-1] / benchmark_equity.iloc[0]) - 1
        bench_cagr = (benchmark_equity.iloc[-1] / benchmark_equity.iloc[0]) ** (1/years) - 1
        metrics['Benchmark_Return_%'] = round(bench_ret * 100, 2)
        metrics['Benchmark_CAGR_%'] = round(bench_cagr * 100, 2)
        metrics['Alpha_%'] = round((cagr - bench_cagr) * 100, 2)
        
    return metrics

def generate_equity_curve_data(equity_curve: pd.DataFrame) -> list:
    """Converts equity curve to JSON-serializable format for charts."""
    data = []
    for date, row in equity_curve.iterrows():
        data.append({
            'date': str(date.date()) if hasattr(date, 'date') else str(date),
            'equity': round(row['Equity'], 2)
        })
    return data

def calculate_drawdown_series(equity_curve: pd.DataFrame) -> list:
    """Returns drawdown percentage series for charting."""
    equity = equity_curve['Equity']
    roll_max = equity.cummax()
    drawdown = ((equity - roll_max) / roll_max * 100)
    data = []
    for date, val in drawdown.items():
        data.append({
            'date': str(date.date()) if hasattr(date, 'date') else str(date),
            'drawdown': round(val, 2)
        })
    return data
