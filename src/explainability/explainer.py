import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance

def explain_global_importance(model, X: pd.DataFrame, y: pd.Series):
    """
    Computes global permutation feature importance for scikit-learn models.
    """
    X_filled = X.fillna(0)
    result = permutation_importance(model, X_filled, y, n_repeats=5, random_state=42, n_jobs=-1)
    
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': result.importances_mean,
        'Std': result.importances_std
    }).sort_values('Importance', ascending=False)
    
    return importance_df

def generate_signal_explanation(row: pd.Series) -> str:
    """
    Generates a natural language explanation for a signal.
    Requires row to have P_* patterns, RSI_14, RS_21d, etc.
    """
    reasons = []
    
    if row.get('P_MomBreakout', 0) == 1:
        reasons.append("Momentum Breakout with high volume")
    if row.get('P_RSI_Reversion', 0) == 1:
        reasons.append(f"RSI oversold ({row.get('RSI_14', 0):.1f}) in an uptrend")
    if row.get('P_RS_Leader', 0) == 1:
        reasons.append(f"Strong relative strength outperforming NIFTY")
    if row.get('P_GoldenCross', 0) == 1:
        reasons.append("Golden Cross (50 EMA > 200 EMA) triggered")
        
    if not reasons:
        if row.get('RSI_14', 50) > 60:
            reasons.append("General strong momentum")
        else:
            reasons.append("Quantitative multi-factor alignment")
            
    return "Signal driven by: " + ", ".join(reasons)
