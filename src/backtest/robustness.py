"""
Robustness & Stress Testing Module
Tests strategy stability across different periods, fee levels, and market regimes.
"""
import pandas as pd
import numpy as np

def sub_period_analysis(equity_curve: pd.DataFrame, periods: list = None) -> list:
    """
    Analyzes performance across distinct sub-periods.
    """
    if periods is None:
        # Auto-generate yearly periods
        years = sorted(equity_curve.index.year.unique())
        periods = [(str(y), f"{y}-01-01", f"{y}-12-31") for y in years]
    
    results = []
    for name, start, end in periods:
        mask = (equity_curve.index >= start) & (equity_curve.index <= end)
        sub = equity_curve[mask]
        if len(sub) < 10:
            continue
            
        start_eq = sub['Equity'].iloc[0]
        end_eq = sub['Equity'].iloc[-1]
        ret = (end_eq / start_eq - 1) * 100
        
        daily_rets = sub['Equity'].pct_change().dropna()
        vol = daily_rets.std() * np.sqrt(252) * 100
        sharpe = (daily_rets.mean() / daily_rets.std()) * np.sqrt(252) if daily_rets.std() > 0 else 0
        
        roll_max = sub['Equity'].cummax()
        max_dd = ((sub['Equity'] - roll_max) / roll_max).min() * 100
        
        results.append({
            'period': name,
            'return_%': round(ret, 2),
            'volatility_%': round(vol, 2),
            'sharpe': round(sharpe, 3),
            'max_dd_%': round(max_dd, 2),
            'trading_days': len(sub)
        })
    return results

def fee_sensitivity(equity_curve_func, fee_levels=[0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03]):
    """
    Tests how different fee levels affect strategy performance.
    equity_curve_func: callable that takes fee_pct and returns (equity_curve, metrics)
    """
    results = []
    for fee in fee_levels:
        try:
            eq, metrics = equity_curve_func(fee)
            results.append({
                'fee_bps': round(fee * 10000),
                'total_return_%': metrics.get('Total_Return_%', 0),
                'sharpe': metrics.get('Sharpe_Ratio', 0),
                'cagr_%': metrics.get('CAGR_%', 0)
            })
        except:
            pass
    return results

def regime_analysis(equity_curve: pd.DataFrame, regime_data: pd.DataFrame) -> list:
    """
    Analyzes performance during different market regimes (Bull/Bear/Sideways).
    """
    results = []
    
    if 'Mkt_Bull' not in regime_data.columns:
        return results
        
    # Align dates
    common_dates = equity_curve.index.intersection(regime_data.index)
    eq = equity_curve.loc[common_dates]
    reg = regime_data.loc[common_dates]
    
    daily_rets = eq['Equity'].pct_change()
    
    for regime_name, mask in [('Bull', reg['Mkt_Bull'] == 1), ('Bear', reg['Mkt_Bull'] == 0)]:
        regime_rets = daily_rets[mask].dropna()
        if len(regime_rets) < 10:
            continue
            
        avg_ret = regime_rets.mean() * 252 * 100
        vol = regime_rets.std() * np.sqrt(252) * 100
        sharpe = (regime_rets.mean() / regime_rets.std()) * np.sqrt(252) if regime_rets.std() > 0 else 0
        win_rate = (regime_rets > 0).mean() * 100
        
        results.append({
            'regime': regime_name,
            'ann_return_%': round(avg_ret, 2),
            'volatility_%': round(vol, 2),
            'sharpe': round(sharpe, 3),
            'daily_win_%': round(win_rate, 1),
            'trading_days': len(regime_rets)
        })
    return results
