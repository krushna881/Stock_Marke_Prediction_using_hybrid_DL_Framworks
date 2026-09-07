import pandas as pd
import numpy as np

def detect_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects quantitative structural and candlestick patterns.
    Returns boolean columns for each pattern.
    """
    df = df.copy()
    patterns = {}
    
    close = df['Close']
    open_ = df['Open']
    high = df['High']
    low = df['Low']
    
    # 1. Momentum Breakout: Price > 20d High AND Vol > 1.5x 20d Vol
    high_20 = high.rolling(20).max().shift(1)
    if 'Vol_Ratio' in df.columns:
        patterns['P_MomBreakout'] = (close > high_20) & (df['Vol_Ratio'] > 1.5)
    
    # 2. RSI Mean Reversion in Bull Market
    if 'RSI_14' in df.columns and 'Mkt_Bull' in df.columns:
        patterns['P_RSI_Reversion'] = (df['RSI_14'] < 30) & (df['Mkt_Bull'] == 1)
        
    # 3. Bollinger Squeeze Breakout
    if 'BB_Width' in df.columns:
        bb_width_min = df['BB_Width'].rolling(20).min().shift(1)
        patterns['P_BBSqueeze'] = (df['BB_Width'] <= bb_width_min * 1.1) & (df['Vol_Ratio'] > 1.2) & (close > open_)
        
    # 4. Bullish Engulfing
    prev_close = close.shift(1)
    prev_open = open_.shift(1)
    is_prev_bear = prev_close < prev_open
    is_bull = close > open_
    engulfing = is_prev_bear & is_bull & (close > prev_open) & (open_ < prev_close)
    patterns['P_BullEngulfing'] = engulfing
    
    # 5. Golden Cross (EMA 50 > EMA 200)
    if 'EMA_50' in df.columns and 'EMA_200' in df.columns:
        prev_50 = df['EMA_50'].shift(1)
        prev_200 = df['EMA_200'].shift(1)
        patterns['P_GoldenCross'] = (df['EMA_50'] > df['EMA_200']) & (prev_50 <= prev_200)
        
    # 6. Relative Strength Leader
    if 'RS_21d' in df.columns and 'Mkt_Bull' in df.columns:
        # Outperforming NIFTY by 2% during market consolidation (not strictly bull)
        patterns['P_RS_Leader'] = (df['RS_21d'] > 0.02) & (df['Mkt_Bull'] == 1)
        
    # Merge patterns into dataframe
    for k, v in patterns.items():
        df[k] = v.astype(int)
        
    return df
