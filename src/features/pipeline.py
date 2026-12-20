import pandas as pd
from .technical import build_technical_features
from .regimes import detect_market_regime, add_relative_strength

# Global feature cache for fast repeated dashboard queries: (sym, len, last_close, last_date, include_sentiment) -> DataFrame
_FEATURE_CACHE = {}

class FeaturePipeline:
    def __init__(self):
        pass

    def run(self, data_dict: dict, bench_symbol: str = '^NSEI', include_sentiment: bool = False) -> dict:
        """
        Runs the feature engineering pipeline over the universe.
        Optionally integrates financial news sentiment features.
        Uses safe content-keyed in-memory cache to eliminate redundant calculations.
        """
        if bench_symbol not in data_dict:
            raise ValueError(f"Benchmark {bench_symbol} missing from data dict.")
            
        bench_df = data_dict[bench_symbol]
        bench_regime = detect_market_regime(bench_df)
        
        featured_data = {}
        for sym, df in data_dict.items():
            if sym == bench_symbol or len(df) < 100:
                continue
            
            # Content-based cache key for deterministic feature caching
            last_close = float(df['Close'].iloc[-1]) if len(df) > 0 and 'Close' in df.columns else 0.0
            last_date = str(df.index[-1]) if len(df) > 0 else ""
            cache_key = (sym, len(df), last_close, last_date, include_sentiment)
            
            if cache_key in _FEATURE_CACHE:
                featured_data[sym] = _FEATURE_CACHE[cache_key].copy()
                continue
                
            # 1. Technicals
            df_tech = build_technical_features(df)
            
            # 2. Patterns
            from src.edges.patterns import detect_patterns
            df_pat = detect_patterns(df_tech)
            
            # 3. Market Context & Relative Strength
            df_full = add_relative_strength(df_pat, bench_regime)

            # 4. Optional Sentiment Integration (live snapshot attached in metadata to prevent historical leakage)
            if include_sentiment:
                try:
                    from src.features.sentiment import build_sentiment_features
                    s_feats = build_sentiment_features(sym)
                    df_full.attrs['live_sentiment'] = s_feats
                except Exception as e:
                    print(f"Error adding sentiment for {sym}: {e}")
            
            # Drop head rows with NaNs caused by rolling lookbacks
            df_full = df_full.dropna(subset=['EMA_50', 'RSI_14'])
            if len(df_full) > 0:
                _FEATURE_CACHE[cache_key] = df_full
                featured_data[sym] = df_full.copy()
                
        return featured_data
