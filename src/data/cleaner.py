"""
Data Cleaning & Validation Module
Handles OHLCV validation, VWAP, returns, and data quality checks.
"""
import pandas as pd
import numpy as np

def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Comprehensive OHLCV data cleaner.
    - Validates datatypes and ranges
    - Handles zero volume, missing values
    - Ensures OHLC consistency
    - Computes VWAP and returns
    """
    df = df.copy()
    
    # Ensure we have all required columns
    required = ['Open', 'High', 'Low', 'Close']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    # 1. Forward fill minor missing price gaps (max 3 consecutive)
    price_cols = ['Open', 'High', 'Low', 'Close']
    df[price_cols] = df[price_cols].ffill(limit=3)
    
    # 2. Remove rows where all prices are still NaN
    df = df.dropna(subset=['Close'])
    
    # 3. Handle volume
    if 'Volume' in df.columns:
        df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce').fillna(0).astype(int)
    else:
        df['Volume'] = 0
    
    # 4. VWAP calculation
    if 'Turnover' in df.columns:
        df['Turnover'] = pd.to_numeric(df['Turnover'], errors='coerce').fillna(0)
        df['VWAP'] = np.where(df['Volume'] > 0, df['Turnover'] / df['Volume'], df['Close'])
    else:
        df['VWAP'] = (df['High'] + df['Low'] + df['Close']) / 3
        
    # 5. OHLC consistency constraints
    df['High'] = df[['Open', 'High', 'Low', 'Close']].max(axis=1)
    df['Low'] = df[['Open', 'High', 'Low', 'Close']].min(axis=1)
    
    # 6. Remove extreme outliers (> 50% single-day move likely bad data)
    df['Return'] = df['Close'].pct_change()
    df = df[df['Return'].abs() < 0.5]  # Filter > 50% daily moves
    df['Return'] = df['Close'].pct_change()  # Recalculate after filter
    
    # 7. Gap detection
    df['Gap_%'] = ((df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1) * 100).round(2)
    
    # 8. Body and shadow sizes for candlestick patterns
    df['Body'] = abs(df['Close'] - df['Open'])
    df['Upper_Shadow'] = df['High'] - df[['Open', 'Close']].max(axis=1)
    df['Lower_Shadow'] = df[['Open', 'Close']].min(axis=1) - df['Low']
    df['Range'] = df['High'] - df['Low']
    
    return df

def get_data_quality_report(df: pd.DataFrame) -> dict:
    """Returns data quality metrics."""
    return {
        'total_rows': len(df),
        'missing_close': df['Close'].isna().sum(),
        'zero_volume_days': (df['Volume'] == 0).sum(),
        'date_range': f"{df.index[0]} to {df.index[-1]}" if hasattr(df.index, 'date') else 'N/A',
        'avg_daily_volume': int(df['Volume'].mean()),
        'max_gap_%': df['Gap_%'].abs().max() if 'Gap_%' in df.columns else 0
    }
