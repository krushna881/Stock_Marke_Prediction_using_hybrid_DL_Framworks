"""Script to download NSE Bhavcopies and build full stock universe."""
import sys, datetime, time
sys.path.insert(0, '.')
from src.data.nse_direct import NSEDirectDownloader
import pandas as pd

dl = NSEDirectDownloader()

# Download multiple trading days to build meaningful price history
dates_to_try = [
    datetime.date(2024, 1, 3), datetime.date(2024, 1, 5),
    datetime.date(2024, 2, 5), datetime.date(2024, 3, 15),
    datetime.date(2024, 4, 15), datetime.date(2024, 5, 15),
    datetime.date(2024, 6, 14), datetime.date(2024, 7, 15),
    datetime.date(2024, 8, 14), datetime.date(2024, 9, 16),
    datetime.date(2024, 10, 14), datetime.date(2024, 11, 14),
    datetime.date(2024, 12, 13), datetime.date(2024, 12, 16),
    datetime.date(2024, 12, 17), datetime.date(2024, 12, 18),
    datetime.date(2024, 12, 19), datetime.date(2024, 12, 20),
    datetime.date(2024, 12, 23), datetime.date(2024, 12, 24),
    datetime.date(2024, 12, 26), datetime.date(2024, 12, 27),
    datetime.date(2025, 1, 3), datetime.date(2025, 1, 6),
]

all_frames = []
for d in dates_to_try:
    print(f"Fetching {d}...", end=" ")
    df = dl.download_bhavcopy(d)
    if len(df) > 0:
        df['Date'] = d
        all_frames.append(df)
        print(f"{len(df)} stocks")
    else:
        print("skip")
    time.sleep(0.5)  # Throttle

if all_frames:
    combined = pd.concat(all_frames, ignore_index=True)
    sym_counts = combined.groupby('SYMBOL').size()
    
    # Get symbols that appear frequently (active, liquid stocks)
    min_appearances = max(2, len(all_frames) // 3)
    active_symbols = sym_counts[sym_counts >= min_appearances].index.tolist()
    
    total_unique = len(combined['SYMBOL'].unique())
    print(f"\nTotal unique EQ symbols across all dates: {total_unique}")
    print(f"Active symbols (appeared in {min_appearances}+ dates): {len(active_symbols)}")
    
    saved = 0
    for sym in sorted(active_symbols):
        stock = combined[combined['SYMBOL'] == sym].copy()
        stock = stock.rename(columns={
            'OPEN': 'Open', 'HIGH': 'High', 'LOW': 'Low', 'CLOSE': 'Close',
            'TOTTRDQTY': 'Volume', 'TOTTRDVAL': 'Turnover'
        })
        keep = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Turnover']
        stock = stock[[c for c in keep if c in stock.columns]]
        stock['Date'] = pd.to_datetime(stock['Date'])
        stock = stock.sort_values('Date').drop_duplicates(subset=['Date'])
        stock.to_csv(f"data/processed/{sym}.csv", index=False)
        saved += 1
    print(f"Saved {saved} stock CSVs to data/processed/")
else:
    print("ERROR: No data downloaded")
