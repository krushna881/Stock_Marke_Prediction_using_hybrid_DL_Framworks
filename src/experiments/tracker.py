import sqlite3
import pandas as pd
import datetime
import json

class ExperimentTracker:
    def __init__(self, db_path='data/experiments.sqlite'):
        self.db_path = db_path
        self._init_db()
        
    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            model_name TEXT,
            params TEXT,
            metrics TEXT,
            backtest_sharpe REAL,
            backtest_cagr REAL
        )
        ''')
        conn.commit()
        conn.close()
        
    def log_run(self, model_name: str, params: dict, metrics: dict):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        sharpe = metrics.get('Sharpe_Ratio', 0.0)
        cagr = metrics.get('CAGR_%', 0.0)
        
        cursor.execute('''
        INSERT INTO runs (timestamp, model_name, params, metrics, backtest_sharpe, backtest_cagr)
        VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            datetime.datetime.now().isoformat(),
            model_name,
            json.dumps(params),
            json.dumps(metrics),
            sharpe,
            cagr
        ))
        conn.commit()
        conn.close()
        
    def get_runs(self) -> pd.DataFrame:
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM runs ORDER BY timestamp DESC", conn)
        conn.close()
        return df
