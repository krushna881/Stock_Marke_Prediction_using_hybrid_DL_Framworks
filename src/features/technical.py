import pandas as pd
import numpy as np

def add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Adds RSI, MACD, Returns, Stochastic"""
    df = df.copy()
    close = df['Close']
    
    # Returns
    for period in [1, 5, 10, 21, 63]:
        df[f'Return_{period}d'] = close.pct_change(period)
        
    # RSI 14
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI_14'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = close.ewm(span=12, adjust=False).mean()
    exp2 = close.ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
    
    # Stochastic
    low_14 = df['Low'].rolling(14).min()
    high_14 = df['High'].rolling(14).max()
    df['Stoch_K'] = 100 * ((close - low_14) / (high_14 - low_14 + 1e-8))
    df['Stoch_D'] = df['Stoch_K'].rolling(3).mean()
    
    return df

def add_trend_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Adds EMAs, SMAs"""
    df = df.copy()
    close = df['Close']
    
    df['EMA_9'] = close.ewm(span=9, adjust=False).mean()
    df['EMA_21'] = close.ewm(span=21, adjust=False).mean()
    df['EMA_50'] = close.ewm(span=50, adjust=False).mean()
    df['EMA_200'] = close.ewm(span=200, adjust=False).mean()
    
    df['Dist_EMA_21'] = (close / df['EMA_21']) - 1
    df['Dist_EMA_200'] = (close / df['EMA_200']) - 1
    
    return df

def add_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Adds ATR, Bollinger Bands, rolling volatility"""
    df = df.copy()
    
    # ATR 14
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()
    
    # Bollinger Bands 20
    sma_20 = df['Close'].rolling(20).mean()
    std_20 = df['Close'].rolling(20).std()
    df['BB_Upper'] = sma_20 + (2 * std_20)
    df['BB_Lower'] = sma_20 - (2 * std_20)
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / sma_20
    df['BB_PctB'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'] + 1e-8)
    
    # Volatility
    df['Vol_21d'] = df['Return_1d'].rolling(21).std() * np.sqrt(252)
    
    return df

def add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Adds Volume SMA, OBV"""
    df = df.copy()
    if 'Volume' in df.columns:
        df['Vol_SMA_20'] = df['Volume'].rolling(20).mean()
        df['Vol_Ratio'] = df['Volume'] / (df['Vol_SMA_20'] + 1e-8)
        
        # OBV
        direction = np.sign(df['Close'].diff()).fillna(0)
        df['OBV'] = (direction * df['Volume']).cumsum()
    return df

def build_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_momentum_indicators(df)
    df = add_trend_indicators(df)
    df = add_volatility_indicators(df)
    df = add_volume_indicators(df)
    return df
