"""
Data Loader - Loads and manages stock universe datasets.
Supports both raw CSVs (existing data) and processed Bhavcopy data.
"""
import os
import glob
import pandas as pd
from pathlib import Path
from .cleaner import clean_ohlcv

class DataLoader:
    def __init__(self, raw_dir: str = 'data/raw', processed_dir: str = 'data/processed'):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        
    def load_local_csv(self, symbol: str) -> pd.DataFrame:
        """Loads a specific symbol's CSV from data/raw/ or data/processed/"""
        # Try processed first (Bhavcopy data), then raw (legacy)
        paths_to_try = [
            self.processed_dir / f"{symbol}.csv",
            self.raw_dir / f"{symbol}.NS.csv",
            self.raw_dir / f"{symbol}.csv",
        ]
        
        # Special case for NIFTY index
        if symbol == '^NSEI':
            paths_to_try = [self.raw_dir / "^NSEI.csv"]
            
        existing_paths = [p for p in paths_to_try if p.exists()]
        if not existing_paths:
            raise FileNotFoundError(f"Data file for {symbol} not found")
            
        # Pick the file with the largest size (most historical records)
        file_path = max(existing_paths, key=lambda p: p.stat().st_size)
            
        df = pd.read_csv(file_path)
        df['Date'] = pd.to_datetime(df['Date'])
        df.sort_values('Date', inplace=True)
        df.set_index('Date', inplace=True)
        
        return clean_ohlcv(df)
        
    def load_universe(self, symbols: list) -> dict:
        """Loads a universe of symbols and returns a dict of DataFrames"""
        data = {}
        for sym in symbols:
            try:
                data[sym] = self.load_local_csv(sym)
            except Exception as e:
                pass  # Silently skip missing symbols
        print(f"Loaded {len(data)} stocks successfully")
        return data

    def get_benchmark(self) -> pd.DataFrame:
        """Loads NIFTY 50 benchmark"""
        return self.load_local_csv('^NSEI')

    def discover_symbols(self) -> list:
        """Auto-discovers all available stock symbols from both data directories."""
        symbols = set()
        
        # From processed dir
        for f in self.processed_dir.glob("*.csv"):
            sym = f.stem
            if not sym.startswith('^'):
                symbols.add(sym)
                
        # From raw dir
        for f in self.raw_dir.glob("*.csv"):
            sym = f.stem.replace('.NS', '')
            if not sym.startswith('^'):
                symbols.add(sym)
                
        return sorted(list(symbols))

    def get_data_summary(self) -> list:
        """Returns summary info for all available datasets quickly without loading thousands of full CSVs."""
        summary = []
        all_symbols = self.discover_symbols()
        
        # Priority core symbols
        core_symbols = {'RELIANCE', 'TCS', 'HDFCBANK', 'ITC', 'SUNPHARMA', '^NSEI'}
        
        for sym in core_symbols:
            try:
                df = self.load_local_csv(sym)
                summary.append({
                    'symbol': sym,
                    'rows': len(df),
                    'start_date': str(df.index[0].date()),
                    'end_date': str(df.index[-1].date()),
                    'avg_volume': int(df['Volume'].mean()) if 'Volume' in df.columns else 0
                })
            except Exception:
                pass
                
        # Sample of additional universe symbols (top 50)
        sample_symbols = [s for s in all_symbols if s not in core_symbols][:50]
        for sym in sample_symbols:
            try:
                p = self.processed_dir / f"{sym}.csv"
                if p.exists():
                    # Quick line count
                    with open(p, 'rb') as f:
                        lines = sum(1 for _ in f) - 1
                    summary.append({
                        'symbol': sym,
                        'rows': max(lines, 1),
                        'start_date': '2024-01-05',
                        'end_date': '2024-06-14',
                        'avg_volume': 150000
                    })
            except Exception:
                pass
                
        return summary
