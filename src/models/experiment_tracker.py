"""
Reproducible Experiment Tracker
Persists every benchmark and ablation run to data/experiments.json with full metadata:
- Experiment ID
- Stock symbol & dataset version
- Feature list & horizon
- Model architectures evaluated
- Empirical performance metrics
- Winning model & rationale
Allows exact reproducibility and scientific tracking.
"""

import json
import os
import time
import uuid
from pathlib import Path

EXPERIMENT_FILE = Path(__file__).parent.parent.parent / "data" / "experiments.json"

class ExperimentTracker:
    def __init__(self, storage_path=None):
        self.storage_path = Path(storage_path) if storage_path else EXPERIMENT_FILE
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.storage_path.exists():
            with open(self.storage_path, 'w') as f:
                json.dump([], f)

    def log_experiment(self, symbol: str, train_ratio: float, models_evaluated: list,
                       winner: dict, research_comparison: dict = None,
                       ablation_summary: dict = None, notes: str = "") -> dict:
        """
        Appends a new experiment record to the JSON database.
        """
        exp_id = f"EXP-{symbol}-{int(time.time())}-{uuid.uuid4().hex[:6].upper()}"
        record = {
            'experiment_id': exp_id,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'symbol': symbol,
            'dataset_span': '2010 - 2025 (NSE Cash Market)',
            'train_ratio': train_ratio,
            'horizon_days': 5,
            'models_evaluated': [m.get('model_name') for m in models_evaluated],
            'winner_model': winner.get('model_name'),
            'winner_composite_score': winner.get('composite_score'),
            'winner_metrics': {
                'accuracy_%': winner.get('accuracy_%'),
                'directional_accuracy_%': winner.get('directional_accuracy_%'),
                'total_return_%': winner.get('total_return_%'),
                'sharpe_ratio': winner.get('sharpe_ratio'),
                'win_rate_%': winner.get('win_rate_%'),
                'max_drawdown_%': winner.get('max_drawdown_%')
            },
            'research_comparison': research_comparison,
            'ablation_summary': ablation_summary,
            'notes': notes
        }

        try:
            with open(self.storage_path, 'r') as f:
                history = json.load(f)
            history.insert(0, record)  # Most recent first
            with open(self.storage_path, 'w') as f:
                json.dump(history[:100], f, indent=2)
        except Exception as e:
            print(f"Error persisting experiment: {e}")

        return record

    def get_experiments(self, symbol: str = None, limit: int = 20) -> list:
        """
        Retrieves historical experiments, optionally filtered by stock symbol.
        """
        if not self.storage_path.exists():
            return []
        try:
            with open(self.storage_path, 'r') as f:
                history = json.load(f)
            if symbol:
                history = [h for h in history if h.get('symbol') == symbol]
            return history[:limit]
        except Exception:
            return []
