"""
Production Safety Guards & Data Freshness Auditing
Strictly prevents automated live trading or real-money order dispatch.
Provides EOD data freshness diagnostics for deployment monitoring.
"""
from datetime import datetime, date
from typing import Dict, Any, List, Optional


# Hard-locked safety configuration: never allow live broker dispatch
EXECUTION_MODE = "SIMULATION_ONLY"
ALLOW_LIVE_TRADING = False


class LiveTradingDisabledError(PermissionError):
    """Raised whenever live order routing or real-money execution is attempted."""
    pass


def assert_simulation_only(action: str = "live_order_execution") -> None:
    """
    Runtime safety guard ensuring the platform cannot place live orders or access real money.
    """
    if not ALLOW_LIVE_TRADING or EXECUTION_MODE != "SIMULATION_ONLY":
        raise LiveTradingDisabledError(
            f"Blocked '{action}': QuantDesk is locked in {EXECUTION_MODE} mode "
            f"(ALLOW_LIVE_TRADING={ALLOW_LIVE_TRADING}). Real-money trading is disabled."
        )
    # Even inside SIMULATION_ONLY mode, reject live-trading attempts explicitly
    raise LiveTradingDisabledError(
        f"Blocked '{action}': Live broker execution is permanently disabled. "
        f"Only paper trading and historical backtest simulation are permitted."
    )


def get_safety_metadata() -> Dict[str, Any]:
    """Returns standardized execution-mode safety metadata for API responses."""
    return {
        "execution_mode": EXECUTION_MODE,
        "live_trading_disabled": not ALLOW_LIVE_TRADING,
        "paper_trading_only": True,
        "disclaimer": "Research & paper-trading simulation only. Not financial advice; no live broker connectivity.",
    }


def check_data_freshness(
    loader,
    symbols: Optional[List[str]] = None,
    reference_date: Optional[date] = None,
    max_stale_trading_days: int = 4,
) -> Dict[str, Any]:
    """
    Inspects the latest EOD bar date across monitored symbols and flags stale market data.
    """
    if symbols is None:
        symbols = ["RELIANCE", "TCS", "HDFCBANK", "ITC", "SUNPHARMA", "^NSEI"]
    ref = reference_date or datetime.now().date()

    symbol_status = {}
    oldest_stale_days = 0
    latest_overall: Optional[date] = None

    for sym in symbols:
        try:
            df = loader.load_local_csv(sym)
            if len(df) == 0:
                symbol_status[sym] = {"status": "EMPTY", "rows": 0, "latest_date": None, "age_days": None}
                continue
            last_dt = df.index[-1].date() if hasattr(df.index[-1], "date") else datetime.fromisoformat(str(df.index[-1])[:10]).date()
            age_days = max(0, (ref - last_dt).days)
            oldest_stale_days = max(oldest_stale_days, age_days)
            if latest_overall is None or last_dt > latest_overall:
                latest_overall = last_dt
            symbol_status[sym] = {
                "status": "FRESH" if age_days <= max_stale_trading_days else "STALE_EOD_ARCHIVE",
                "rows": int(len(df)),
                "start_date": str(df.index[0].date()),
                "latest_date": str(last_dt),
                "age_days": int(age_days),
            }
        except Exception as exc:
            symbol_status[sym] = {"status": "ERROR", "error": str(exc), "rows": 0, "latest_date": None, "age_days": None}

    is_stale = oldest_stale_days > max_stale_trading_days or latest_overall is None
    return {
        "checked_on": str(ref),
        "latest_bar_date": str(latest_overall) if latest_overall else None,
        "max_age_days": int(oldest_stale_days),
        "is_stale": bool(is_stale),
        "freshness_status": "STALE_EOD_ARCHIVE" if is_stale else "FRESH",
        "warning": (
            f"Historical EOD dataset ends on {latest_overall} ({oldest_stale_days} days old). "
            "Safe for historical simulation/demonstration only; update NSE Bhavcopy before paper-trading today's session."
            if is_stale else None
        ),
        "symbols": symbol_status,
    }
