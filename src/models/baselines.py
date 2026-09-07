import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge, LogisticRegression

class BaselineModels:
    def __init__(self):
        self.rf_reg = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
        self.rf_clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        self.ridge = Ridge(alpha=1.0)
        self.logreg = LogisticRegression(max_iter=1000)
        
    def fit(self, X_train: pd.DataFrame, y_ret_train: pd.Series, y_dir_train: pd.Series):
        print("Training Baselines...")
        # Impute NaNs for sklearn
        X_train = X_train.fillna(0)
        
        self.rf_reg.fit(X_train, y_ret_train)
        self.rf_clf.fit(X_train, y_dir_train)
        self.ridge.fit(X_train, y_ret_train)
        self.logreg.fit(X_train, y_dir_train)
        
    def predict(self, X_test: pd.DataFrame):
        X_test = X_test.fillna(0)
        return {
            'rf_ret': self.rf_reg.predict(X_test),
            'rf_dir_prob': self.rf_clf.predict_proba(X_test)[:, 1],
            'ridge_ret': self.ridge.predict(X_test),
            'logreg_dir_prob': self.logreg.predict_proba(X_test)[:, 1]
        }
        
def rule_based_dual_ema(df: pd.DataFrame) -> pd.Series:
    """Baseline rule: Dual EMA Crossover (EMA_21 > EMA_50)"""
    return (df['EMA_21'] > df['EMA_50']).astype(int)
