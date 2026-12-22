"""
Script to refresh NSE EOD datasets cleanly without overwriting existing history.
Supports:
  --refresh-core : Incrementally appends new sessions after each CSV's latest date
                   for core NSE equities (RELIANCE, TCS, HDFCBANK, ITC, SUNPHARMA) & ^NSEI.
  --days N       : Downloads the last N calendar days of NSE Bhavcopy universe into data/processed/.
"""
import sys
import time
import socket
import argparse
import datetime
from pathlib import Path
import pandas as pd

project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.nse_direct import NSEDirectDownloader

CORE_SYMBOLS = ["RELIANCE", "TCS", "HDFCBANK", "ITC", "SUNPHARMA"]


def _append_unique_rows(csv_path: Path, new_df: pd.DataFrame) -> int:
    """Appends only newer, non-duplicate trading sessions to an existing OHLCV CSV."""
    if new_df is None or len(new_df) == 0:
        return 0
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing["Date"] = pd.to_datetime(existing["Date"]).dt.strftime("%Y-%m-%d")
        new_df = new_df.copy()
        new_df["Date"] = pd.to_datetime(new_df["Date"]).dt.strftime("%Y-%m-%d")
        existing_dates = set(existing["Date"])
        delta = new_df[~new_df["Date"].isin(existing_dates)]
        if len(delta) == 0:
            return 0
        combined = pd.concat([existing, delta], ignore_index=True)
        combined = combined.sort_values("Date").drop_duplicates(subset=["Date"])
        combined.to_csv(csv_path, index=False)
        return len(delta)
    else:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        new_df.to_csv(csv_path, index=False)
        return len(new_df)


def refresh_core_history(end_date: datetime.date = None) -> dict:
    """
    Incrementally fetches new sessions beyond each core symbol's latest EOD bar.
    Never fabricates or extrapolates prices if the network/source is unreachable.
    """
    end_dt = end_date or datetime.date.today()
    raw_dir = Path("data/raw")
    dl = NSEDirectDownloader()
    summary = {}

    # Determine earliest missing date across core CSVs
    latest_dates = {}
    for sym in CORE_SYMBOLS:
        p = raw_dir / f"{sym}.NS.csv"
        if p.exists():
            df_cur = pd.read_csv(p, usecols=["Date"])
            latest_dates[sym] = pd.to_datetime(df_cur["Date"]).max().date()
        else:
            latest_dates[sym] = end_dt - datetime.timedelta(days=30)

    min_last = min(latest_dates.values())
    start_dt = min_last + datetime.timedelta(days=1)
    if start_dt > end_dt:
        print(f"Core CSVs are already up to date through {end_dt}.")
        return {sym: {"added_rows": 0, "latest_date": str(dt)} for sym, dt in latest_dates.items()}

    print(f"Refreshing core NSE Bhavcopies from {start_dt} to {end_dt}...")
    try:
        socket.getaddrinfo("archives.nseindia.com", 443)
    except OSError as exc:
        print(
            f"WARNING: Network unavailable for NSE archives ({exc}). "
            "Existing historical CSVs preserved untouched; /api/health will report STALE_EOD_ARCHIVE."
        )
        return summary

    bhav_df = dl.download_date_range(start_dt, end_dt)
    if len(bhav_df) == 0:
        print(
            "WARNING: No NSE Bhavcopy rows fetched (network may be offline, blocked, or market closed). "
            "Existing historical CSVs preserved untouched."
        )
    else:
        for sym in CORE_SYMBOLS:
            hist = dl.build_stock_history(bhav_df, sym)
            added = _append_unique_rows(raw_dir / f"{sym}.NS.csv", hist)
            summary[sym] = {"added_rows": added, "previous_latest": str(latest_dates[sym])}
            print(f"  {sym:<10}: +{added} new bars")

    # Refresh ^NSEI benchmark via yfinance if available
    try:
        import yfinance as yf
        nsei_path = raw_dir / "^NSEI.csv"
        nsei_last = pd.to_datetime(pd.read_csv(nsei_path, usecols=["Date"])["Date"]).max().date() if nsei_path.exists() else start_dt
        if nsei_last < end_dt:
            yf_df = yf.download("^NSEI", start=str(nsei_last + datetime.timedelta(days=1)), end=str(end_dt + datetime.timedelta(days=1)), progress=False)
            if yf_df is not None and len(yf_df) > 0:
                yf_df = yf_df.reset_index()
                if isinstance(yf_df.columns, pd.MultiIndex):
                    yf_df.columns = [c[0] for c in yf_df.columns]
                keep = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in yf_df.columns]
                added_idx = _append_unique_rows(nsei_path, yf_df[keep])
                summary["^NSEI"] = {"added_rows": added_idx, "previous_latest": str(nsei_last)}
                print(f"  {'^NSEI':<10}: +{added_idx} new bars")
    except Exception as exc:
        print(f"  ^NSEI refresh skipped ({exc}). Existing benchmark CSV preserved.")

    return summary


def download_recent_universe(days: int = 30):
    """Downloads recent Bhavcopy window into data/processed/ for broad universe discovery."""
    dl = NSEDirectDownloader()
    end_dt = datetime.date.today()
    start_dt = end_dt - datetime.timedelta(days=days)
    print(f"Fetching universe Bhavcopies ({start_dt} to {end_dt})...")
    saved = dl.download_and_save_universe(start_dt, end_dt, min_trading_days=max(2, days // 4))
    print(f"Saved {len(saved)} universe CSVs to data/processed/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NSE EOD Data Refresh Utility")
    parser.add_argument("--refresh-core", action="store_true", help="Incrementally update core 5 NSE stocks & ^NSEI benchmark")
    parser.add_argument("--days", type=int, default=30, help="Trailing calendar days to fetch for broad universe when --refresh-core is not set")
    args = parser.parse_args()

    if args.refresh_core:
        refresh_core_history()
    else:
        download_recent_universe(days=args.days)
