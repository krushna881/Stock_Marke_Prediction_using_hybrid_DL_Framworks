import pandas as pd
import numpy as np
from scipy import stats

def compute_forward_returns(df: pd.DataFrame, horizons=[1, 5, 10, 20]) -> pd.DataFrame:
    """Adds forward returns (future percentage change)."""
    df = df.copy()
    for h in horizons:
        df[f'Fwd_Ret_{h}d'] = df['Close'].shift(-h) / df['Close'] - 1
    return df

def test_edge(df: pd.DataFrame, pattern_col: str, horizon: int = 5) -> dict:
    """
    Statistically tests a pattern's predictive power.
    """
    fwd_col = f'Fwd_Ret_{horizon}d'
    
    # Isolate instances where pattern is true and we have forward returns
    mask = (df[pattern_col] == 1) & (df[fwd_col].notna())
    occurrences = df[mask]
    n = len(occurrences)
    
    if n < 5:
        return {'pattern': pattern_col, 'horizon': horizon, 'n': n, 'mean_ret': 0, 'win_rate': 0, 't_stat': 0, 'p_value': 1.0}
        
    rets = occurrences[fwd_col].values
    mean_ret = np.mean(rets)
    win_rate = np.sum(rets > 0) / n
    
    # 1-sample t-test testing H0: mean == 0
    t_stat, p_val = stats.ttest_1samp(rets, 0.0)
    
    # Strategy Sharpe (Annualized approx for holding period)
    # Volatility of the forward returns
    vol = np.std(rets) + 1e-8
    sharpe = (mean_ret / vol) * np.sqrt(252 / horizon)
    
    return {
        'pattern': pattern_col,
        'horizon': horizon,
        'n': n,
        'mean_ret': mean_ret,
        'win_rate': win_rate,
        't_stat': t_stat,
        'p_value': p_val,
        'sharpe': sharpe
    }

class EdgeDiscoverySystem:
    def __init__(self, horizons=[1, 5, 10, 20]):
        self.horizons = horizons
        
    def discover_edges(self, featured_data: dict) -> pd.DataFrame:
        """
        Runs statistical tests for all patterns across all stocks.
        Returns aggregated edge statistics.
        """
        all_results = []
        for sym, df in featured_data.items():
            df_fwd = compute_forward_returns(df, self.horizons)
            
            pattern_cols = [c for c in df_fwd.columns if c.startswith('P_')]
            
            for p in pattern_cols:
                for h in self.horizons:
                    res = test_edge(df_fwd, p, h)
                    res['symbol'] = sym
                    all_results.append(res)
                    
        # Aggregate across symbols
        res_df = pd.DataFrame(all_results)
        
        # Group by pattern and horizon to get market-wide edge stability
        agg_df = res_df.groupby(['pattern', 'horizon']).agg(
            total_n=('n', 'sum'),
            avg_mean_ret=('mean_ret', 'mean'),
            avg_win_rate=('win_rate', 'mean'),
            avg_sharpe=('sharpe', 'mean'),
            mean_t_stat=('t_stat', 'mean'),
            median_p_value=('p_value', 'median')
        ).reset_index()
        
        return agg_df
