def calculate_trade_costs(trade_val: float, is_buy: bool, is_delivery: bool = True) -> float:
    """
    Calculates realistic transaction costs for NSE India cash market.
    Defaults to equity delivery charges.
    """
    # 1. Brokerage (Zerodha style: 0 for delivery, flat 20 for intraday)
    brokerage = 0.0 if is_delivery else min(20.0, trade_val * 0.0003)
    
    # 2. STT / CTT
    # Delivery: 0.1% on both buy and sell
    # Intraday: 0.025% on sell side only
    if is_delivery:
        stt = trade_val * 0.001
    else:
        stt = trade_val * 0.00025 if not is_buy else 0.0
        
    # 3. Transaction charges (NSE: 0.00325%)
    txn_charges = trade_val * 0.0000325
    
    # 4. GST: 18% on (brokerage + txn_charges)
    gst = (brokerage + txn_charges) * 0.18
    
    # 5. SEBI charges: ₹10 per crore (0.0001%)
    sebi = trade_val * 0.000001
    
    # 6. Stamp duty: 0.015% on buy side only for delivery
    stamp_duty = trade_val * 0.00015 if is_buy and is_delivery else 0.0
    
    total_cost = brokerage + stt + txn_charges + gst + sebi + stamp_duty
    return total_cost

def apply_slippage(price: float, is_buy: bool, slippage_bps: float = 5.0) -> float:
    """Applies slippage in basis points."""
    multiplier = 1 + (slippage_bps / 10000.0) if is_buy else 1 - (slippage_bps / 10000.0)
    return price * multiplier
