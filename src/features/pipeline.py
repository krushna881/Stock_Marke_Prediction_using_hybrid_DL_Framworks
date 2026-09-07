import pandas as pd
from .technical import build_technical_features
from .regimes import detect_market_regime, add_relative_strength

class FeaturePipeline:
    def __init__(self):
        pass

    def run(self, data_dict: dict, bench_symbol: str = '^NSEI', include_sentiment: bool = False) -> dict:
        """
        Runs the feature engineering pipeline over the universe.
        Optionally integrates financial news sentiment features.
        """
        if bench_symbol not in data_dict:
            raise ValueError(f"Benchmark {bench_symbol} missing from data dict.")
            
        print("Detecting market regimes...")
        bench_df = data_dict[bench_symbol]
        bench_regime = detect_market_regime(bench_df)
        
        featured_data = {}
        for sym, df in data_dict.items():
            if sym == bench_symbol or len(df) < 100:
                continue
                
            # 1. Technicals
            df_tech = build_technical_features(df)
            
            # 2. Patterns
            from src.edges.patterns import detect_patterns
            df_pat = detect_patterns(df_tech)
            
            # 3. Market Context & Relative Strength
            df_full = add_relative_strength(df_pat, bench_regime)

            # 4. Optional Sentiment Integration
            if include_sentiment:
                try:
                    from src.features.sentiment import build_sentiment_features
                    s_feats = build_sentiment_features(sym)
                    for k, v in s_feats.items():
                        df_full[k] = v
                except Exception as e:
                    print(f"Error adding sentiment for {sym}: {e}")
            
            # Drop head rows with NaNs caused by rolling lookbacks
            df_full = df_full.dropna(subset=['EMA_50', 'RSI_14'])
            if len(df_full) > 0:
                featured_data[sym] = df_full
                
        print(f"Features engineered for {len(featured_data)} valid stocks with >= 100 days history (sentiment={include_sentiment})")
        return featured_data
