import numpy as np

def size_equal_weight(capital: float, max_positions: int) -> float:
    return capital / max_positions

def size_volatility_parity(capital: float, atr: float, target_risk_pct: float = 0.01) -> float:
    """
    Sizes position so that 1 ATR move equals target_risk_pct of total capital.
    """
    risk_amount = capital * target_risk_pct
    if atr <= 0:
        return 0.0
    shares = risk_amount / atr
    return shares
