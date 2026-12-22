import sys
from pathlib import Path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.loader import DataLoader
from src.features.pipeline import FeaturePipeline
from src.models.walk_forward import run_walk_forward_validation

def main():
    loader = DataLoader()
    bench = loader.get_benchmark()
    pipeline = FeaturePipeline()
    print("=== 5-STOCK CHRONOLOGICAL WALK-FORWARD VALIDATION (3 FOLDS EACH) ===")
    for sym in ["RELIANCE", "TCS", "HDFCBANK", "ITC", "SUNPHARMA"]:
        df = loader.load_local_csv(sym)
        feat = pipeline.run({sym: df, "^NSEI": bench}, include_sentiment=False)[sym]
        wf = run_walk_forward_validation(feat, num_folds=3)
        s = wf["summary"]
        print(
            f"{sym:<10} | MeanDirAcc={s['mean_directional_accuracy_%']}% "
            f"(std={s['std_directional_accuracy_%']}%) | "
            f"MeanSharpe={s['mean_sharpe_ratio']} | MeanRet={s['mean_period_return_%']}% | "
            f"Stability={s['walk_forward_stability_score']}"
        )

if __name__ == "__main__":
    main()
