"""
NSE Direct Data Downloader - Full Universe Edition
Downloads ALL NSE cash market equity data directly from NSE India archives.
No yfinance dependency. Uses official Bhavcopy archives via curl_cffi.
"""
import os
import io
import zipfile
import datetime
import time
import pandas as pd
import numpy as np
from pathlib import Path
from curl_cffi import requests

class NSEDirectDownloader:
    """
    Downloads NSE India Cash Market data directly from official NSE archives.
    Supports full-universe Bhavcopy downloads and individual symbol histories.
    """
    def __init__(self, raw_dir='data/raw', processed_dir='data/processed'):
        self.session = requests.Session(impersonate='chrome120')
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.archives_bhav_base = 'https://archives.nseindia.com/content/historical/EQUITIES'
        
    def download_bhavcopy(self, date: datetime.date) -> pd.DataFrame:
        """Download official NSE Cash Market Bhavcopy for a given date (supports both legacy and modern UDiFF formats)."""
        year = date.strftime("%Y")
        month_str = date.strftime("%b").upper()
        month_num = date.strftime("%m")
        day_str = date.strftime("%d")
        
        # 1. Try modern UDiFF format first (post July 2024)
        udiff_url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{day_str}{month_num}{year}.csv"
        try:
            resp = self.session.get(udiff_url, headers={'Referer': 'https://www.nseindia.com/'}, timeout=15)
            if resp.status_code == 200 and len(resp.content) > 1000:
                df = pd.read_csv(io.BytesIO(resp.content))
                # Clean whitespace from column names and values
                df.columns = [c.strip() for c in df.columns]
                for col in df.select_dtypes(include='object').columns:
                    df[col] = df[col].astype(str).str.strip()
                if 'SERIES' in df.columns:
                    df = df[df['SERIES'] == 'EQ'].copy()
                # Map modern column names to standard
                rename_map = {
                    'OPEN_PRICE': 'OPEN', 'HIGH_PRICE': 'HIGH', 'LOW_PRICE': 'LOW',
                    'CLOSE_PRICE': 'CLOSE', 'LAST_PRICE': 'LAST', 'TTL_TRD_QNTY': 'TOTTRDQTY',
                    'TURNOVER_LACS': 'TOTTRDVAL', 'NO_OF_TRADES': 'TOTALTRADES'
                }
                df.rename(columns=rename_map, inplace=True)
                if 'TOTTRDVAL' in df.columns:
                    # Convert lakhs to absolute rupees
                    df['TOTTRDVAL'] = pd.to_numeric(df['TOTTRDVAL'], errors='coerce') * 100000.0
                return df
        except Exception:
            pass

        # 2. Try legacy zipped format (pre July 2024)
        filename = f"cm{day_str}{month_str}{year}bhav.csv.zip"
        url = f"{self.archives_bhav_base}/{year}/{month_str}/{filename}"
        
        try:
            resp = self.session.get(url, headers={'Referer': 'https://archives.nseindia.com/'}, timeout=15)
            if resp.status_code == 200 and len(resp.content) > 1000:
                zf = zipfile.ZipFile(io.BytesIO(resp.content))
                csv_filename = zf.namelist()[0]
                with zf.open(csv_filename) as f:
                    df = pd.read_csv(f)
                df.columns = [c.strip() for c in df.columns]
                if 'SERIES' in df.columns:
                    df = df[df['SERIES'] == 'EQ'].copy()
                return df
        except Exception as e:
            print(f"  Error for {date}: {e}")
            
        return pd.DataFrame()

    def download_date_range(self, start_date: datetime.date, end_date: datetime.date, 
                            progress_callback=None) -> pd.DataFrame:
        """
        Downloads Bhavcopies for a range of trading dates.
        Returns a single concatenated DataFrame with all EQ records.
        """
        all_frames = []
        current = start_date
        total_days = (end_date - start_date).days + 1
        downloaded = 0
        skipped = 0
        
        while current <= end_date:
            # Skip weekends
            if current.weekday() >= 5:
                current += datetime.timedelta(days=1)
                continue
                
            df = self.download_bhavcopy(current)
            if len(df) > 0:
                df['Date'] = current
                all_frames.append(df)
                downloaded += 1
                if progress_callback:
                    progress_callback(current, downloaded, skipped)
            else:
                skipped += 1
                
            current += datetime.timedelta(days=1)
            # Throttle to avoid rate limiting
            time.sleep(0.3)
            
        if all_frames:
            return pd.concat(all_frames, ignore_index=True)
        return pd.DataFrame()

    def build_stock_history(self, bhav_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Extracts and formats history for a single stock from Bhavcopy data."""
        stock = bhav_df[bhav_df['SYMBOL'] == symbol].copy()
        if len(stock) == 0:
            return pd.DataFrame()
            
        stock = stock.rename(columns={
            'OPEN': 'Open', 'HIGH': 'High', 'LOW': 'Low', 'CLOSE': 'Close',
            'TOTTRDQTY': 'Volume', 'TOTTRDVAL': 'Turnover', 'TOTALTRADES': 'Trades'
        })
        
        keep_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Turnover', 'Trades']
        stock = stock[[c for c in keep_cols if c in stock.columns]]
        stock['Date'] = pd.to_datetime(stock['Date'])
        stock = stock.sort_values('Date').reset_index(drop=True)
        
        for col in ['Open', 'High', 'Low', 'Close', 'Volume', 'Turnover']:
            if col in stock.columns:
                stock[col] = pd.to_numeric(stock[col], errors='coerce')
                
        return stock

    def get_all_symbols(self, bhav_df: pd.DataFrame, min_days: int = 200) -> list:
        """Gets list of all EQ symbols that have at least min_days of data."""
        counts = bhav_df.groupby('SYMBOL').size()
        return sorted(counts[counts >= min_days].index.tolist())

    def download_and_save_universe(self, start_date: datetime.date, end_date: datetime.date,
                                    min_trading_days: int = 200):
        """
        Downloads full Bhavcopy data and saves individual stock CSVs.
        This is the main entry point for building the full universe.
        """
        print(f"=== NSE Full Universe Download ===")
        print(f"Date range: {start_date} to {end_date}")
        
        def progress(date, dl, skip):
            if dl % 20 == 0:
                print(f"  Downloaded {dl} trading days... (current: {date})")
        
        print("Step 1: Downloading Bhavcopies...")
        bhav_df = self.download_date_range(start_date, end_date, progress_callback=progress)
        
        if len(bhav_df) == 0:
            print("ERROR: No data downloaded!")
            return {}
            
        print(f"  Total records: {len(bhav_df)}")
        
        print("Step 2: Extracting symbols...")
        symbols = self.get_all_symbols(bhav_df, min_days=min_trading_days)
        print(f"  Found {len(symbols)} stocks with >= {min_trading_days} trading days")
        
        print("Step 3: Saving individual stock files...")
        saved = {}
        for sym in symbols:
            stock_df = self.build_stock_history(bhav_df, sym)
            if len(stock_df) > 0:
                path = self.processed_dir / f"{sym}.csv"
                stock_df.to_csv(path, index=False)
                saved[sym] = len(stock_df)
                
        print(f"  Saved {len(saved)} stock histories to {self.processed_dir}")
        return saved


# Sector mapping for major NSE stocks
SECTOR_MAP = {
    'RELIANCE': 'Energy', 'TCS': 'IT', 'HDFCBANK': 'Banking', 'INFY': 'IT',
    'ICICIBANK': 'Banking', 'HINDUNILVR': 'FMCG', 'ITC': 'FMCG', 'SBIN': 'Banking',
    'BHARTIARTL': 'Telecom', 'KOTAKBANK': 'Banking', 'LT': 'Infrastructure',
    'AXISBANK': 'Banking', 'ASIANPAINT': 'Consumer', 'MARUTI': 'Auto',
    'SUNPHARMA': 'Pharma', 'TITAN': 'Consumer', 'BAJFINANCE': 'NBFC',
    'WIPRO': 'IT', 'HCLTECH': 'IT', 'NTPC': 'Power', 'ONGC': 'Energy',
    'POWERGRID': 'Power', 'TATAMOTORS': 'Auto', 'TATASTEEL': 'Metals',
    'JSWSTEEL': 'Metals', 'ULTRACEMCO': 'Cement', 'TECHM': 'IT',
    'M&M': 'Auto', 'INDUSINDBK': 'Banking', 'ADANIENT': 'Conglomerate',
    'ADANIPORTS': 'Infrastructure', 'BAJAJFINSV': 'NBFC', 'COALINDIA': 'Mining',
    'DRREDDY': 'Pharma', 'CIPLA': 'Pharma', 'EICHERMOT': 'Auto',
    'GRASIM': 'Cement', 'DIVISLAB': 'Pharma', 'BPCL': 'Energy',
    'HEROMOTOCO': 'Auto', 'APOLLOHOSP': 'Healthcare', 'TATACONSUM': 'FMCG',
    'NESTLEIND': 'FMCG', 'BRITANNIA': 'FMCG', 'BAJAJ-AUTO': 'Auto',
    'HINDALCO': 'Metals', 'SBILIFE': 'Insurance', 'HDFCLIFE': 'Insurance',
    'SHREECEM': 'Cement', 'UPL': 'Chemicals'
}

def get_sector(symbol: str) -> str:
    return SECTOR_MAP.get(symbol, 'Other')


if __name__ == '__main__':
    dl = NSEDirectDownloader()
    # Quick test: download 5 trading days
    import datetime
    start = datetime.date(2024, 12, 20)
    end = datetime.date(2024, 12, 30)
    saved = dl.download_and_save_universe(start, end, min_trading_days=3)
    print(f"Test complete: {len(saved)} symbols saved")
