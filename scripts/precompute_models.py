"""
Precomputes PyTorch models and benchmark evaluation curves for the core stock universe:
RELIANCE, TCS, HDFCBANK, ITC, SUNPHARMA.
Saves model checkpoints to data/models/ and benchmark cache to data/benchmark_cache/.
"""
import sys
import time
from pathlib import Path

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.loader import DataLoader
from src.features.pipeline import FeaturePipeline
from src.models.benchmark_suite import run_full_benchmark

def precompute_all():
    loader = DataLoader()
    bench_df = loader.get_benchmark()
    pipeline = FeaturePipeline()
    
    symbols = ['RELIANCE', 'TCS', 'HDFCBANK', 'ITC', 'SUNPHARMA']
    print(f"=== Starting Precomputation for {len(symbols)} Stocks ===")
    
    total_start = time.time()
    for i, sym in enumerate(symbols, 1):
        print(f"\n[{i}/{len(symbols)}] Processing {sym}...")
        t0 = time.time()
        stock_df = loader.load_local_csv(sym)
        featured_dict = pipeline.run({sym: stock_df, '^NSEI': bench_df}, include_sentiment=False)
        df_full = featured_dict[sym]
        
        # Run benchmark and save all 7 model checkpoints + daily_test_series
        res = run_full_benchmark(df=df_full, train_ratio=0.8, include_sentiment=False, symbol=sym)
        t1 = time.time()
        print(f"[{i}/{len(symbols)}] Finished {sym} in {t1 - t0:.2f}s | Winner: {res['winner']['model_name']} (Score: {res['winner']['composite_score']})")

    print(f"\n=== All {len(symbols)} stocks precomputed in {time.time() - total_start:.2f}s ===")

if __name__ == '__main__':
    precompute_all()
