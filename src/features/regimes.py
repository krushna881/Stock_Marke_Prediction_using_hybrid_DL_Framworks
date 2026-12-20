import pandas as pd
import numpy as np

def detect_market_regime(bench_df: pd.DataFrame) -> pd.DataFrame:
    """
    Classifies NIFTY 50 into trend and volatility regimes.
    Returns a dataframe aligned by index with categorical regimes.
    """
    df = bench_df.copy()
    close = df['Close']
    
    # Needs 200d EMA
    ema_200 = close.ewm(span=200, adjust=False).mean()
    
    # Volatility bounds
    daily_ret = close.pct_change(fill_method=None)
    vol_21 = daily_ret.rolling(21).std() * np.sqrt(252)
    
    # Regime Logic
    df['Mkt_Bull'] = (close > ema_200).astype(int)
    
    # Quantile thresholds for vol
    vol_75 = vol_21.rolling(252).quantile(0.75)
    vol_25 = vol_21.rolling(252).quantile(0.25)
    
    df['Mkt_High_Vol'] = (vol_21 > vol_75).astype(int)
    df['Mkt_Low_Vol'] = (vol_21 < vol_25).astype(int)
    
    return df[['Mkt_Bull', 'Mkt_High_Vol', 'Mkt_Low_Vol', 'Close']].rename(columns={'Close': 'Bench_Close'})

def add_relative_strength(stock_df: pd.DataFrame, bench_regime: pd.DataFrame) -> pd.DataFrame:
    """
    Merges market regime and calculates relative strength (Alpha).
    """
    df = stock_df.join(bench_regime, how='left')
    
    # Relative strength: Stock Return - Benchmark Return
    stock_ret = df['Close'].pct_change(21, fill_method=None)
    bench_ret = df['Bench_Close'].pct_change(21, fill_method=None)
    df['RS_21d'] = stock_ret - bench_ret
    
    # 63d Beta estimation
    stock_1d = df['Close'].pct_change(fill_method=None)
    bench_1d = df['Bench_Close'].pct_change(fill_method=None)
    
    cov = stock_1d.rolling(63).cov(bench_1d)
    var = bench_1d.rolling(63).var()
    df['Beta_63d'] = cov / (var + 1e-8)
    
    return df
