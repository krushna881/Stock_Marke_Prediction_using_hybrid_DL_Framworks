import pandas as pd
import numpy as np

def calculate_edge_score(edge_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Computes a composite Edge Score (0-100) based on statistical metrics.
    """
    df = edge_stats.copy()
    
    # Sigmoidal scaling for components
    # 1. P-value score (Lower is better, <0.05 gives high score)
    df['score_p'] = np.where(df['median_p_value'] < 0.05, 100, 
                             np.maximum(0, 100 - (df['median_p_value'] * 200)))
                             
    # 2. Win rate score (Target > 55%)
    df['score_win'] = np.clip((df['avg_win_rate'] - 0.50) * 500, 0, 100)
    
    # 3. Sharpe score 
    df['score_sharpe'] = np.clip(df['avg_sharpe'] * 50, 0, 100)
    
    # 4. Sample size penalty (Need at least 100 occurrences market-wide)
    penalty = np.clip(df['total_n'] / 100.0, 0, 1)
    
    # Composite Score
    df['Edge_Score'] = ((df['score_p'] * 0.3) + (df['score_win'] * 0.4) + (df['score_sharpe'] * 0.3)) * penalty
    df['Edge_Score'] = df['Edge_Score'].round(2)
    
    return df.sort_values('Edge_Score', ascending=False)
