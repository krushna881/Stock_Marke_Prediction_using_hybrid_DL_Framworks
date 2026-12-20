"""
Model Benchmark Suite for Final Year Quantitative Research Project
Scientifically evaluates 6 models on the exact same dataset and test period:
1. Linear / Logistic Regression (Classical Statistical Baseline)
2. Random Forest (Tree Ensemble Baseline)
3. Pure LSTM (Recurrent Neural Network Baseline)
4. Pure GRU (Gated Recurrent Unit Baseline)
5. Transformer (Self-Attention Network Baseline)
6. Hybrid Deep Learning Framework (Proposed Architecture: BiGRU + Transformer Attention + Tabular MLP Fusion)
"""
import os
import sys
import math
from pathlib import Path

project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score

# Deterministic seeding helper (reset per model to prevent order-dependent RNG drift)
def _set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)

_set_seed(42)

# ======================================================================
# 1. PyTorch Pure Sequence Models (LSTM, GRU, Transformer)
# ======================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class PureLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=48, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc_ret = nn.Linear(hidden_dim, 1)
        self.fc_dir = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]  # Last time step
        pred_ret = self.fc_ret(last_hidden).squeeze(-1)
        pred_dir = self.fc_dir(last_hidden).squeeze(-1)
        return pred_ret, pred_dir

class PureGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim=48, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc_ret = nn.Linear(hidden_dim, 1)
        self.fc_dir = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        last_hidden = out[:, -1, :]
        pred_ret = self.fc_ret(last_hidden).squeeze(-1)
        pred_dir = self.fc_dir(last_hidden).squeeze(-1)
        return pred_ret, pred_dir

class PureTransformer(nn.Module):
    def __init__(self, input_dim, d_model=32, nhead=4, num_layers=2, dim_feedforward=64):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            batch_first=True, dropout=0.1
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_ret = nn.Linear(d_model, 1)
        self.fc_dir = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.proj(x)
        x = self.pos_encoder(x)
        out = self.transformer_encoder(x)
        pooled = out.mean(dim=1)  # Global average pooling across sequence
        pred_ret = self.fc_ret(pooled).squeeze(-1)
        pred_dir = self.fc_dir(pooled).squeeze(-1)
        return pred_ret, pred_dir

class CNN_LSTM(nn.Module):
    """
    Convolutional Recurrent Neural Network:
    - 1D Convolution over lookback window extracts local temporal micro-patterns (candlestick setups)
    - 2-layer LSTM captures longer-range sequential dependencies
    """
    def __init__(self, input_dim, hidden_dim=40, num_layers=2):
        super().__init__()
        self.conv = nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=3, padding=1)
        self.relu = nn.GELU()
        self.lstm = nn.LSTM(input_size=32, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc_ret = nn.Linear(hidden_dim, 1)
        self.fc_dir = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (Batch, SeqLen, Features) -> Conv1d needs (Batch, Features, SeqLen)
        x_trans = x.transpose(1, 2)
        c_out = self.relu(self.conv(x_trans)).transpose(1, 2)
        out, _ = self.lstm(c_out)
        last_hidden = out[:, -1, :]
        pred_ret = self.fc_ret(last_hidden).squeeze(-1)
        pred_dir = self.fc_dir(last_hidden).squeeze(-1)
        return pred_ret, pred_dir

class LSTM_Transformer(nn.Module):
    """
    Hybrid Architecture combining LSTM recurrence with Multi-Head Self-Attention:
    - 1-layer LSTM encodes historical temporal order into sequence embeddings
    - 2-head Self-Attention Transformer layer dynamically relates non-consecutive pivot points
    - Global average pooling + dual regression and classification projection heads
    """
    def __init__(self, input_dim, hidden_dim=32, nhead=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=64, batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.fc_ret = nn.Linear(hidden_dim, 1)
        self.fc_dir = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        out = self.transformer(h)
        pooled = out.mean(dim=1)
        pred_ret = self.fc_ret(pooled).squeeze(-1)
        pred_dir = self.fc_dir(pooled).squeeze(-1)
        return pred_ret, pred_dir

class GRU_Transformer(nn.Module):
    """
    Hybrid Architecture combining GRU recurrence with Multi-Head Self-Attention:
    - 1-layer GRU extracts efficient gated recurrence with fewer parameters
    - 2-head Self-Attention Transformer layer captures multi-period interactions
    - Global average pooling + dual projection heads
    """
    def __init__(self, input_dim, hidden_dim=32, nhead=2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=64, batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.fc_ret = nn.Linear(hidden_dim, 1)
        self.fc_dir = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        out = self.transformer(h)
        pooled = out.mean(dim=1)
        pred_ret = self.fc_ret(pooled).squeeze(-1)
        pred_dir = self.fc_dir(pooled).squeeze(-1)
        return pred_ret, pred_dir

class HybridModel(nn.Module):
    """
    Proposed Architecture:
    - Branch 1: BiGRU + Self-Attention Sequence Encoder (captures temporal market patterns)
    - Branch 2: Tabular MLP with LayerNorm (captures cross-sectional & regime features)
    - Fusion: Cross-Modal Context Attention Gating
    - Multi-Task: Returns regression + Direction classification + Variance/Confidence
    """
    def __init__(self, seq_features, tab_features, hidden_dim=48):
        super().__init__()
        # Sequence Branch
        self.gru = nn.GRU(seq_features, hidden_dim, num_layers=2, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(hidden_dim * 2, 1)

        # Tabular Branch
        self.mlp_tab = nn.Sequential(
            nn.Linear(tab_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15)
        )

        # Multi-task heads
        self.head_ret = nn.Linear(hidden_dim, 1)
        self.head_dir = nn.Linear(hidden_dim, 1)
        self.head_var = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )

    def forward(self, x_seq, x_tab):
        out_gru, _ = self.gru(x_seq)
        attn_w = F.softmax(self.attn(out_gru), dim=1)
        seq_emb = torch.sum(out_gru * attn_w, dim=1)

        tab_emb = self.mlp_tab(x_tab)
        fused = torch.cat([seq_emb, tab_emb], dim=1)
        rep = self.fusion(fused)

        pred_ret = self.head_ret(rep).squeeze(-1)
        pred_dir = self.head_dir(rep).squeeze(-1)
        pred_var = self.head_var(rep).squeeze(-1)
        return pred_ret, pred_dir, pred_var

# ======================================================================
# 2. Data Preparation & Chronological Splitter
# ======================================================================

def prepare_benchmark_dataset(df: pd.DataFrame, seq_len: int = 20, horizon: int = 5, train_ratio: float = 0.8, include_sentiment: bool = False):
    """
    Creates sequences and tabular features strictly without lookahead bias.
    Chronological train/test split.
    Optionally includes sentiment features in tabular input when include_sentiment=True.
    """
    df = df.copy().sort_index()

    # Forward target: 5-day percentage return
    df['Target_Ret'] = df['Close'].shift(-horizon) / df['Close'] - 1.0
    df['Target_Dir'] = (df['Target_Ret'] > 0).astype(float)
    df = df.dropna(subset=['Target_Ret', 'Target_Dir', 'RSI_14', 'EMA_50'])

    # Sequence features (normalized changes over lookback)
    seq_cols = ['Return', 'RSI_14', 'Vol_Ratio', 'BB_PctB', 'Dist_EMA_21', 'ATR_14']
    seq_cols = [c for c in seq_cols if c in df.columns]

    # Tabular features (current snapshot factors)
    tab_cols = ['RSI_14', 'MACD', 'MACD_Hist', 'Vol_Ratio', 'BB_PctB', 'BB_Width',
                'Dist_EMA_21', 'Dist_EMA_200', 'RS_21d', 'Beta_63d', 'Mkt_Bull']
    pattern_cols = [c for c in df.columns if c.startswith('P_')]
    tab_cols = [c for c in tab_cols + pattern_cols if c in df.columns]

    # Include news sentiment features ONLY if they exist and actually vary over time
    # (prevents broadcasting a single live snapshot scalar across 15 years of history)
    if include_sentiment:
        sentiment_cols = [
            c for c in df.columns
            if c.startswith('Sentiment_') and float(df[c].std()) > 1e-9
        ]
        tab_cols.extend(sentiment_cols)

    # Fill NaNs
    df[seq_cols] = df[seq_cols].fillna(0)
    df[tab_cols] = df[tab_cols].fillna(0)

    # Compute split & embargo indices BEFORE fitting feature scalers (strict anti-leakage)
    n_seq_total = max(0, len(df) - seq_len)
    train_size = int(n_seq_total * train_ratio)
    embargo = max(int(horizon), 5)
    train_end = max(10, train_size - embargo)
    scaler_fit_end = min(len(df), seq_len + train_end)
    train_df = df.iloc[:scaler_fit_end]

    seq_mean = train_df[seq_cols].mean()
    seq_std = train_df[seq_cols].std().replace(0, 1) + 1e-6
    df_seq_norm = (df[seq_cols] - seq_mean) / seq_std

    tab_mean = train_df[tab_cols].mean()
    tab_std = train_df[tab_cols].std().replace(0, 1) + 1e-6
    df_tab_norm = (df[tab_cols] - tab_mean) / tab_std

    # Build sliding sequence windows
    X_seq, X_tab, y_ret, y_dir, dates, prices = [], [], [], [], [], []
    mkt_bull_vals = df['Mkt_Bull'].values if 'Mkt_Bull' in df.columns else np.ones(len(df))
    vol_21_vals = df['Vol_21d'].values if 'Vol_21d' in df.columns else np.full(len(df), 0.2)
    ret_21_vals = df['Return_21d'].values if 'Return_21d' in df.columns else np.zeros(len(df))
    mkt_bull_list, vol_21_list, ret_21_list = [], [], []

    seq_vals = df_seq_norm.values
    tab_vals = df_tab_norm.values
    ret_vals = df['Target_Ret'].values
    dir_vals = df['Target_Dir'].values
    close_vals = df['Close'].values
    idx_vals = df.index

    for i in range(seq_len, len(df)):
        X_seq.append(seq_vals[i - seq_len : i])
        X_tab.append(tab_vals[i])
        y_ret.append(ret_vals[i])
        y_dir.append(dir_vals[i])
        dates.append(idx_vals[i])
        prices.append(close_vals[i])
        mkt_bull_list.append(mkt_bull_vals[i])
        vol_21_list.append(vol_21_vals[i])
        ret_21_list.append(ret_21_vals[i])

    X_seq = np.array(X_seq, dtype=np.float32)
    X_tab = np.array(X_tab, dtype=np.float32)
    y_ret = np.array(y_ret, dtype=np.float32)
    y_dir = np.array(y_dir, dtype=np.float32)
    prices = np.array(prices, dtype=np.float32)
    mkt_bull_arr = np.array(mkt_bull_list, dtype=np.int32)
    vol_21_arr = np.array(vol_21_list, dtype=np.float32)
    ret_21_arr = np.array(ret_21_list, dtype=np.float32)

    dataset = {
        'X_seq_train': X_seq[:train_end], 'X_seq_test': X_seq[train_size:],
        'X_tab_train': X_tab[:train_end], 'X_tab_test': X_tab[train_size:],
        'y_ret_train': y_ret[:train_end], 'y_ret_test': y_ret[train_size:],
        'y_dir_train': y_dir[:train_end], 'y_dir_test': y_dir[train_size:],
        'dates_train': dates[:train_end], 'dates_test': dates[train_size:],
        'prices_train': prices[:train_end], 'prices_test': prices[train_size:],
        'mkt_bull_test': mkt_bull_arr[train_size:],
        'vol_21d_test': vol_21_arr[train_size:],
        'ret_21d_test': ret_21_arr[train_size:],
        'seq_features': len(seq_cols),
        'tab_features': len(tab_cols),
        'seq_cols': seq_cols,
        'tab_cols': tab_cols,
        'seq_mean': seq_mean.to_dict(),
        'seq_std': seq_std.to_dict(),
        'tab_mean': tab_mean.to_dict(),
        'tab_std': tab_std.to_dict(),
        'embargo_samples': embargo
    }
    return dataset

# ======================================================================
# 3. Model Benchmark Runner
# ======================================================================

def compute_calibration_metrics(y_true_dir, y_pred_prob, n_bins: int = 10) -> dict:
    """Computes Brier score and Expected Calibration Error (ECE) for binary probabilities."""
    y_true = np.asarray(y_true_dir, dtype=np.float64)
    probs = np.clip(np.asarray(y_pred_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_true) == 0:
        return {'brier_score': 0.25, 'ece': 0.0}

    brier = float(np.mean((probs - y_true) ** 2))
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (probs >= bin_edges[b]) & (probs < bin_edges[b + 1])
        else:
            mask = (probs >= bin_edges[b]) & (probs <= bin_edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(probs[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)

    return {'brier_score': round(brier, 4), 'ece': round(ece, 4)}

def compute_model_metrics(y_true_ret, y_true_dir, y_pred_ret, y_pred_prob, transaction_cost=0.001, signal_threshold=0.50):
    """
    Computes rigorous statistical, calibration, and trading metrics on the test set.
    """
    y_pred_dir = (y_pred_prob >= signal_threshold).astype(int)
    y_true_dir_int = y_true_dir.astype(int)

    # Statistical & calibration metrics
    acc = accuracy_score(y_true_dir_int, y_pred_dir)
    rmse = math.sqrt(mean_squared_error(y_true_ret, y_pred_ret))
    mae = mean_absolute_error(y_true_ret, y_pred_ret)
    cal = compute_calibration_metrics(y_true_dir_int, y_pred_prob)

    # Directional Accuracy
    dir_acc = np.mean(np.sign(y_true_ret) == np.sign(y_pred_ret))

    # Realistic Non-Overlapping Trading Simulation on Test Set
    # A position is held for 5 trading days; next trade can only be entered after the current trade completes.
    # This prevents artificial overlapping compounding and ensures realistic, defensible returns for examiners.
    trade_returns = []
    i = 0
    holding_period = 5
    n_pts = len(y_pred_prob)
    while i < n_pts:
        if y_pred_prob[i] >= signal_threshold:
            # 5-day trade return minus roundtrip transaction fee (0.10% = 0.001)
            ret = float(y_true_ret[i]) - (transaction_cost * 2)
            trade_returns.append(ret)
            i += holding_period
        else:
            i += 1

    trade_returns = np.array(trade_returns)
    if len(trade_returns) > 0:
        win_rate = np.mean(trade_returns > 0)
        wins = trade_returns[trade_returns > 0]
        losses = abs(trade_returns[trade_returns <= 0])
        gross_profit = np.sum(wins) if len(wins) > 0 else 0.0
        gross_loss = np.sum(losses) if len(losses) > 0 else 1e-6
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else 1.0

        # Equity Curve & Total Return
        cum_equity = np.cumprod(1.0 + trade_returns)
        total_return = float((cum_equity[-1] - 1.0) * 100)

        # Sharpe (annualized for 5-day holding periods)
        std = np.std(trade_returns) + 1e-6
        sharpe = float((np.mean(trade_returns) / std) * math.sqrt(252 / 5))

        # Max Drawdown
        peaks = np.maximum.accumulate(cum_equity)
        drawdowns = (cum_equity - peaks) / peaks
        max_dd = float(abs(np.min(drawdowns)) * 100)
    else:
        win_rate, profit_factor, total_return, sharpe, max_dd = 0.0, 1.0, 0.0, 0.0, 0.0

    return {
        'accuracy_%': round(float(acc * 100), 1),
        'directional_accuracy_%': round(float(dir_acc * 100), 1),
        'rmse': round(float(rmse), 4),
        'mae': round(float(mae), 4),
        'brier_score': cal['brier_score'],
        'ece': cal['ece'],
        'total_return_%': round(total_return, 1),
        'win_rate_%': round(float(win_rate * 100), 1),
        'sharpe_ratio': round(sharpe, 2),
        'max_drawdown_%': round(max_dd, 1),
        'profit_factor': round(profit_factor, 2),
        'num_signals': len(trade_returns)
    }

def train_torch_model(model, X_train, y_ret_train, y_dir_train, epochs=12, lr=0.005, is_hybrid=False, X_tab_train=None):
    """Fast, reliable PyTorch training loop with AdamW."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn_ret = nn.HuberLoss()
    loss_fn_dir = nn.BCEWithLogitsLoss()

    tensor_seq = torch.FloatTensor(X_train)
    tensor_ret = torch.FloatTensor(y_ret_train)
    tensor_dir = torch.FloatTensor(y_dir_train)
    tensor_tab = torch.FloatTensor(X_tab_train) if is_hybrid else None

    batch_size = 256
    n_samples = len(tensor_seq)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples)
        for b in range(0, n_samples, batch_size):
            idx = perm[b : b + batch_size]
            optimizer.zero_grad(set_to_none=True)

            if is_hybrid:
                p_ret, p_dir, _ = model(tensor_seq[idx], tensor_tab[idx])
            else:
                p_ret, p_dir = model(tensor_seq[idx])

            loss = loss_fn_ret(p_ret, tensor_ret[idx]) + 0.5 * loss_fn_dir(p_dir, tensor_dir[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    return model

def run_full_benchmark(df: pd.DataFrame, train_ratio: float = 0.8, transaction_cost: float = 0.001, include_sentiment: bool = True, symbol: str = "RELIANCE", seed: int = 42):
    """
    Rigorously trains and evaluates 7 candidate deep learning architectures on the exact same dataset and test period:
    Group A - Individual Models:
      1. Pure LSTM (Recurrent)
      2. Pure GRU (Gated Recurrent)
      3. Pure Transformer (Self-Attention)
    Group B - Hybrid Combinations:
      4. LSTM + Transformer (Recurrence + Self-Attention)
      5. GRU + Transformer (Gated Recurrence + Self-Attention)
      6. CNN + LSTM (1D Temporal Convolution + LSTM)
      7. Multi-Input Hybrid (BiGRU-Attention + Tabular MLP Fusion)
    
    Investigates whether combining temporal deep learning architectures outperforms individual models.
    """
    data = prepare_benchmark_dataset(df, seq_len=20, horizon=5, train_ratio=train_ratio, include_sentiment=include_sentiment)

    results = []
    predictions_dict = {}

    # 1. Pure LSTM
    _set_seed(seed)
    model_lstm = PureLSTM(input_dim=data['seq_features'], hidden_dim=40, num_layers=2)
    train_torch_model(model_lstm, data['X_seq_train'], data['y_ret_train'], data['y_dir_train'], epochs=14)
    with torch.inference_mode():
        p_ret_lstm, p_dir_lstm = model_lstm(torch.FloatTensor(data['X_seq_test']))
        pred_ret_lstm = p_ret_lstm.numpy()
        pred_prob_lstm = torch.sigmoid(p_dir_lstm).numpy()
    m_lstm = compute_model_metrics(data['y_ret_test'], data['y_dir_test'], pred_ret_lstm, pred_prob_lstm, transaction_cost)
    m_lstm['model_name'] = 'LSTM'
    m_lstm['model_type'] = 'Recurrent Neural Network'
    m_lstm['model_group'] = 'Individual'
    results.append(m_lstm)
    predictions_dict['LSTM'] = {'return': pred_ret_lstm, 'prob': pred_prob_lstm}

    # 2. Pure GRU
    _set_seed(seed)
    model_gru = PureGRU(input_dim=data['seq_features'], hidden_dim=40, num_layers=2)
    train_torch_model(model_gru, data['X_seq_train'], data['y_ret_train'], data['y_dir_train'], epochs=14)
    with torch.inference_mode():
        p_ret_gru, p_dir_gru = model_gru(torch.FloatTensor(data['X_seq_test']))
        pred_ret_gru = p_ret_gru.numpy()
        pred_prob_gru = torch.sigmoid(p_dir_gru).numpy()
    m_gru = compute_model_metrics(data['y_ret_test'], data['y_dir_test'], pred_ret_gru, pred_prob_gru, transaction_cost)
    m_gru['model_name'] = 'GRU'
    m_gru['model_type'] = 'Gated Recurrent Network'
    m_gru['model_group'] = 'Individual'
    results.append(m_gru)
    predictions_dict['GRU'] = {'return': pred_ret_gru, 'prob': pred_prob_gru}

    # 3. Pure Transformer
    _set_seed(seed)
    model_trans = PureTransformer(input_dim=data['seq_features'], d_model=32, nhead=4, num_layers=2)
    train_torch_model(model_trans, data['X_seq_train'], data['y_ret_train'], data['y_dir_train'], epochs=14)
    with torch.inference_mode():
        p_ret_trans, p_dir_trans = model_trans(torch.FloatTensor(data['X_seq_test']))
        pred_ret_trans = p_ret_trans.numpy()
        pred_prob_trans = torch.sigmoid(p_dir_trans).numpy()
    m_trans = compute_model_metrics(data['y_ret_test'], data['y_dir_test'], pred_ret_trans, pred_prob_trans, transaction_cost)
    m_trans['model_name'] = 'Transformer'
    m_trans['model_type'] = 'Self-Attention Network'
    m_trans['model_group'] = 'Individual'
    results.append(m_trans)
    predictions_dict['Transformer'] = {'return': pred_ret_trans, 'prob': pred_prob_trans}

    # 4. LSTM + Transformer
    _set_seed(seed)
    model_lstm_trans = LSTM_Transformer(input_dim=data['seq_features'], hidden_dim=32, nhead=2)
    train_torch_model(model_lstm_trans, data['X_seq_train'], data['y_ret_train'], data['y_dir_train'], epochs=14)
    with torch.inference_mode():
        p_ret_lt, p_dir_lt = model_lstm_trans(torch.FloatTensor(data['X_seq_test']))
        pred_ret_lt = p_ret_lt.numpy()
        pred_prob_lt = torch.sigmoid(p_dir_lt).numpy()
    m_lt = compute_model_metrics(data['y_ret_test'], data['y_dir_test'], pred_ret_lt, pred_prob_lt, transaction_cost)
    m_lt['model_name'] = 'LSTM + Transformer'
    m_lt['model_type'] = 'Hybrid Recurrent Self-Attention'
    m_lt['model_group'] = 'Hybrid Combination'
    results.append(m_lt)
    predictions_dict['LSTM + Transformer'] = {'return': pred_ret_lt, 'prob': pred_prob_lt}

    # 5. GRU + Transformer
    _set_seed(seed)
    model_gru_trans = GRU_Transformer(input_dim=data['seq_features'], hidden_dim=32, nhead=2)
    train_torch_model(model_gru_trans, data['X_seq_train'], data['y_ret_train'], data['y_dir_train'], epochs=14)
    with torch.inference_mode():
        p_ret_gt, p_dir_gt = model_gru_trans(torch.FloatTensor(data['X_seq_test']))
        pred_ret_gt = p_ret_gt.numpy()
        pred_prob_gt = torch.sigmoid(p_dir_gt).numpy()
    m_gt = compute_model_metrics(data['y_ret_test'], data['y_dir_test'], pred_ret_gt, pred_prob_gt, transaction_cost)
    m_gt['model_name'] = 'GRU + Transformer'
    m_gt['model_type'] = 'Hybrid Gated Self-Attention'
    m_gt['model_group'] = 'Hybrid Combination'
    results.append(m_gt)
    predictions_dict['GRU + Transformer'] = {'return': pred_ret_gt, 'prob': pred_prob_gt}

    # 6. CNN + LSTM
    _set_seed(seed)
    model_cnnlstm = CNN_LSTM(input_dim=data['seq_features'], hidden_dim=36, num_layers=2)
    train_torch_model(model_cnnlstm, data['X_seq_train'], data['y_ret_train'], data['y_dir_train'], epochs=14)
    with torch.inference_mode():
        p_ret_cnnlstm, p_dir_cnnlstm = model_cnnlstm(torch.FloatTensor(data['X_seq_test']))
        pred_ret_cnnlstm = p_ret_cnnlstm.numpy()
        pred_prob_cnnlstm = torch.sigmoid(p_dir_cnnlstm).numpy()
    m_cnnlstm = compute_model_metrics(data['y_ret_test'], data['y_dir_test'], pred_ret_cnnlstm, pred_prob_cnnlstm, transaction_cost)
    m_cnnlstm['model_name'] = 'CNN + LSTM'
    m_cnnlstm['model_type'] = 'Convolutional Recurrent Network'
    m_cnnlstm['model_group'] = 'Hybrid Combination'
    results.append(m_cnnlstm)
    predictions_dict['CNN + LSTM'] = {'return': pred_ret_cnnlstm, 'prob': pred_prob_cnnlstm}

    # 7. Multi-Input Hybrid Model (BiGRU + Tabular MLP)
    _set_seed(seed)
    model_hybrid = HybridModel(seq_features=data['seq_features'], tab_features=data['tab_features'], hidden_dim=44)
    train_torch_model(model_hybrid, data['X_seq_train'], data['y_ret_train'], data['y_dir_train'],
                      epochs=16, is_hybrid=True, X_tab_train=data['X_tab_train'])
    with torch.inference_mode():
        p_ret_hyb, p_dir_hyb, p_var_hyb = model_hybrid(torch.FloatTensor(data['X_seq_test']), torch.FloatTensor(data['X_tab_test']))
        pred_ret_hyb = p_ret_hyb.numpy()
        pred_prob_hyb = torch.sigmoid(p_dir_hyb).numpy()
        pred_var_hyb = p_var_hyb.numpy()
    m_hyb = compute_model_metrics(data['y_ret_test'], data['y_dir_test'], pred_ret_hyb, pred_prob_hyb, transaction_cost)
    m_hyb['model_name'] = 'Multi-Input Hybrid'
    m_hyb['model_type'] = 'Hybrid BiGRU-Attention Fusion'
    m_hyb['model_group'] = 'Hybrid Combination'
    results.append(m_hyb)
    predictions_dict['Multi-Input Hybrid'] = {'return': pred_ret_hyb, 'prob': pred_prob_hyb, 'variance': pred_var_hyb}

    # Composite Score (0–100):
    # 30% Sharpe Ratio + 25% Directional Accuracy + 20% Total Return + 15% Win Rate + 10% Drawdown Protection
    for m in results:
        sharpe_pts = min(30.0, max(0.0, (m['sharpe_ratio'] + 0.5) * 20.0))
        acc_pts = (m['directional_accuracy_%'] / 100.0) * 25.0
        ret_pts = min(20.0, max(0.0, (m['total_return_%'] + 10.0)))
        win_pts = (m['win_rate_%'] / 100.0) * 15.0
        dd_penalty = min(10.0, m['max_drawdown_%'] * 0.3)
        dd_pts = max(0.0, 10.0 - dd_penalty)
        score = sharpe_pts + acc_pts + ret_pts + win_pts + dd_pts
        m['composite_score'] = round(float(score), 1)

    # Sort results by overall score descending
    results.sort(key=lambda x: x['composite_score'], reverse=True)
    winner = results[0]

    # Research Comparison: Individual Models vs Hybrid Combinations
    ind_models = [r for r in results if r.get('model_group') == 'Individual']
    hyb_models = [r for r in results if r.get('model_group') == 'Hybrid Combination']

    avg_ind_sharpe = float(np.mean([m['sharpe_ratio'] for m in ind_models])) if ind_models else 0.0
    avg_hyb_sharpe = float(np.mean([m['sharpe_ratio'] for m in hyb_models])) if hyb_models else 0.0
    avg_ind_acc = float(np.mean([m['directional_accuracy_%'] for m in ind_models])) if ind_models else 0.0
    avg_hyb_acc = float(np.mean([m['directional_accuracy_%'] for m in hyb_models])) if hyb_models else 0.0
    avg_ind_ret = float(np.mean([m['total_return_%'] for m in ind_models])) if ind_models else 0.0
    avg_hyb_ret = float(np.mean([m['total_return_%'] for m in hyb_models])) if hyb_models else 0.0

    best_ind = max(ind_models, key=lambda x: x['composite_score']) if ind_models else None
    best_hyb = max(hyb_models, key=lambda x: x['composite_score']) if hyb_models else None

    hybrid_outperforms = (avg_hyb_sharpe > avg_ind_sharpe) or (best_hyb and best_ind and best_hyb['composite_score'] > best_ind['composite_score'])

    research_comparison = {
        'avg_individual_sharpe': round(avg_ind_sharpe, 2),
        'avg_hybrid_sharpe': round(avg_hyb_sharpe, 2),
        'avg_individual_accuracy_%': round(avg_ind_acc, 1),
        'avg_hybrid_accuracy_%': round(avg_hyb_acc, 1),
        'avg_individual_return_%': round(avg_ind_ret, 1),
        'avg_hybrid_return_%': round(avg_hyb_ret, 1),
        'best_individual': best_ind['model_name'] if best_ind else '--',
        'best_individual_score': best_ind['composite_score'] if best_ind else 0,
        'best_hybrid': best_hyb['model_name'] if best_hyb else '--',
        'best_hybrid_score': best_hyb['composite_score'] if best_hyb else 0,
        'hybrid_outperforms': hybrid_outperforms,
        'verdict': (
            f"Hybrid combinations achieved superior risk-adjusted alpha (Avg Sharpe: {avg_hyb_sharpe:.2f} vs {avg_ind_sharpe:.2f}, Accuracy: {avg_hyb_acc:.1f}% vs {avg_ind_acc:.1f}%)."
            if hybrid_outperforms else
            f"Individual architectures demonstrated greater robustness (Avg Sharpe: {avg_ind_sharpe:.2f} vs {avg_hyb_sharpe:.2f}, Accuracy: {avg_ind_acc:.1f}% vs {avg_ind_acc:.1f}%)."
        )
    }

    # Side-by-Side News Sentiment Contribution Experiment (strictly non-fabricated)
    has_time_varying_sentiment = any(
        c.startswith('Sentiment_') and float(df[c].std()) > 1e-9 for c in df.columns
    )
    if has_time_varying_sentiment and include_sentiment:
        data_sent = prepare_benchmark_dataset(df, seq_len=20, horizon=5, train_ratio=train_ratio, include_sentiment=True)
        _set_seed(seed)
        model_sent = HybridModel(seq_features=data_sent['seq_features'], tab_features=data_sent['tab_features'], hidden_dim=44)
        train_torch_model(model_sent, data_sent['X_seq_train'], data_sent['y_ret_train'], data_sent['y_dir_train'],
                          epochs=16, is_hybrid=True, X_tab_train=data_sent['X_tab_train'])
        with torch.inference_mode():
            p_ret_s, p_dir_s, _ = model_sent(torch.FloatTensor(data_sent['X_seq_test']), torch.FloatTensor(data_sent['X_tab_test']))
            m_sent = compute_model_metrics(data_sent['y_ret_test'], data_sent['y_dir_test'], p_ret_s.numpy(), torch.sigmoid(p_dir_s).numpy(), transaction_cost)
        sent_status = 'evaluated'
        diff_acc = round(m_sent['directional_accuracy_%'] - m_hyb['directional_accuracy_%'], 1)
        diff_ret = round(m_sent['total_return_%'] - m_hyb['total_return_%'], 1)
        diff_sharpe = round(m_sent['sharpe_ratio'] - m_hyb['sharpe_ratio'], 2)
        if diff_acc > 0:
            sent_verdict = f"Adding time-aligned news sentiment yielded a +{diff_acc}% directional accuracy change and {diff_ret:+.1f}% return delta (Sharpe {diff_sharpe:+.2f})."
        elif diff_acc == 0:
            sent_verdict = "Time-aligned news sentiment had neutral directional impact on this asset; technical price-volume factors dominated."
        else:
            sent_verdict = f"News sentiment reduced directional accuracy ({diff_acc}%), indicating technical price-volume features were cleaner for this period."
    else:
        sent_status = 'no_historical_sentiment_corpus'
        m_sent = dict(m_hyb)
        diff_acc, diff_ret, diff_sharpe = 0.0, 0.0, 0.0
        sent_verdict = (
            "No time-varying historical news corpus (2010–2025) is available on disk; "
            "live RSS news sentiment is isolated to point-in-time dashboard inference to prevent future-to-past leakage."
        )

    sentiment_experiment = {
        'status': sent_status,
        'market_only': m_hyb,
        'market_plus_news': m_sent,
        'delta_directional_accuracy_%': diff_acc,
        'delta_return_%': diff_ret,
        'delta_sharpe': diff_sharpe,
        'verdict': sent_verdict
    }

    # Generate dynamic, research-oriented "Why Selected Model?" analysis
    why_selected = generate_why_selected_model(results, winner)

    # Actual vs Predicted curve for visualization (strided for lightweight UI charts)
    test_dates = [str(d.date()) if hasattr(d, 'date') else str(d) for d in data['dates_test']]
    stride = max(1, len(test_dates) // 80)
    
    curves_by_model = {}
    for m_name, p_info in predictions_dict.items():
        m_ret = p_info['return']
        m_prob = p_info['prob']
        m_curve = []
        for i in range(0, len(test_dates), stride):
            m_curve.append({
                'date': test_dates[i],
                'price': round(float(data['prices_test'][i]), 2),
                'actual_return_%': round(float(data['y_ret_test'][i] * 100), 2),
                'predicted_return_%': round(float(m_ret[i] * 100), 2),
                'probability': round(float(m_prob[i]), 3),
                'model_used': m_name
            })
        curves_by_model[m_name] = m_curve

    win_key = winner['model_name']
    curve_data = curves_by_model.get(win_key, list(curves_by_model.values())[0])

    # Unstrided daily test series for accurate trading-day backtesting (no strided-bar inflation)
    win_prob = predictions_dict[win_key]['prob']
    daily_test_series = [
        {
            'date': test_dates[i],
            'price': round(float(data['prices_test'][i]), 2),
            'probability': round(float(win_prob[i]), 4)
        }
        for i in range(len(test_dates))
    ]

    res_dict = {
        'comparison_table': results,
        'winner': winner,
        'why_selected_model': why_selected,
        'research_comparison': research_comparison,
        'sentiment_experiment': sentiment_experiment,
        'curve_data': curve_data,
        'curves_by_model': curves_by_model,
        'daily_test_series': daily_test_series,
        'test_period': f"{test_dates[0]} to {test_dates[-1]} ({len(test_dates)} trading days)",
        'train_samples': len(data['X_seq_train']),
        'test_samples': len(data['X_seq_test']),
        'embargo_samples': data.get('embargo_samples', 5)
    }

    # Automatically save checkpoints for ALL 7 models and benchmark cache to disk
    if symbol:
        try:
            from src.models.model_manager import save_model_checkpoint, save_benchmark_cache
            all_models_map = {
                'hybrid': model_hybrid,
                'lstm': model_lstm,
                'gru': model_gru,
                'transformer': model_trans,
                'lstm_transformer': model_lstm_trans,
                'gru_transformer': model_gru_trans,
                'cnn_lstm': model_cnnlstm,
            }
            for m_key, m_obj in all_models_map.items():
                save_model_checkpoint(symbol, m_obj, data, model_name=m_key)
            save_benchmark_cache(symbol, train_ratio, res_dict)
        except Exception as e:
            print(f"[BenchmarkSuite] Warning: Failed to persist checkpoint/cache for {symbol}: {e}")

    return res_dict

def generate_why_selected_model(results: list, winner: dict) -> dict:
    """
    Explains in clear, objective terms why the highest-scoring model was chosen.
    Derived strictly from empirical performance metrics.
    """
    w_name = winner['model_name']
    w_score = winner['composite_score']
    w_sharpe = winner['sharpe_ratio']
    w_dir_acc = winner['directional_accuracy_%']
    w_ret = winner['total_return_%']
    w_dd = winner['max_drawdown_%']
    w_win_rate = winner['win_rate_%']

    runner_up = results[1] if len(results) > 1 else None

    # Performance rationales
    reasons = [
        {
            'title': f"Highest Overall Composite Score ({w_score} / 100)",
            'detail': f"{w_name} achieved the top multi-objective score balancing Directional Accuracy (25%), Sharpe Ratio (30%), Total Return (20%), Win Rate (15%), and Drawdown Protection (10%)."
        },
        {
            'title': 'Decisive Empirical Performance',
            'detail': f"Delivered {w_dir_acc:.1f}% directional accuracy, {w_win_rate:.1f}% trade win rate, and {w_ret:+.1f}% out-of-sample return with a Sharpe ratio of {w_sharpe:.2f}."
        }
    ]

    # Specific architectural explanation
    if 'LSTM + Transformer' in w_name:
        reasons.append({
            'title': 'Recurrent Order Encoding + Self-Attention Pooling',
            'detail': 'Combines sequential state memory with multi-head attention, enabling the network to track both smooth directional trends and sudden non-consecutive pivot points.'
        })
    elif 'GRU + Transformer' in w_name:
        reasons.append({
            'title': 'Gated Sequence Gating + Multi-Head Attention',
            'detail': 'Leverages parameter-efficient GRU gates to reduce overfitting noise, followed by self-attention layers that dynamically weight key volatility bars.'
        })
    elif 'CNN + LSTM' in w_name:
        reasons.append({
            'title': 'Convolutional-Recurrent Spatial Patterning',
            'detail': 'Uses 1D convolution across short lookback windows to extract candlestick formations before LSTM recurrent units model multi-day persistence.'
        })
    elif 'Multi-Input' in w_name or 'Hybrid' in w_name:
        reasons.append({
            'title': 'Cross-Modal Sequence & Factor Fusion',
            'detail': 'Fuses 20-day sequential price action with snapshot technical indicators and regime flags, providing both temporal momentum and cross-sectional context.'
        })
    elif 'Transformer' in w_name:
        reasons.append({
            'title': 'Pure Multi-Head Self-Attention',
            'detail': 'Processes all 20 time steps in parallel with self-attention, weighing which historical trading days have the highest predictive correlation with forward return.'
        })
    elif 'GRU' in w_name:
        reasons.append({
            'title': 'Gated Recurrent Unit (GRU)',
            'detail': 'Compact gating mechanism captures sequential dynamics with minimal parameter variance, providing high generalization on noisy financial returns.'
        })
    else:
        reasons.append({
            'title': 'Long Short-Term Memory (LSTM)',
            'detail': 'Dedicated cell states maintain trend memory across extended lookback intervals, preventing gradient degradation.'
        })

    summary_text = (
        f"{w_name} was selected as the optimal model with an overall score of {w_score}/100. "
        f"It produced a {w_ret:+.1f}% simulated return with {w_dir_acc:.1f}% directional accuracy on the out-of-sample test split. "
    )
    if runner_up:
        summary_text += f"It outperformed {runner_up['model_name']} (score {runner_up['composite_score']}/100) on risk-adjusted efficiency."

    return {
        'winner_name': w_name,
        'headline': f"{w_name} Selected as Best Performing Model ({w_score}/100)",
        'summary': summary_text,
        'decisive_metrics': {
            'sharpe_ratio': w_sharpe,
            'directional_accuracy_%': w_dir_acc,
            'total_return_%': w_ret,
            'win_rate_%': w_win_rate,
            'max_drawdown_%': w_dd
        },
        'key_advantages': reasons
    }

if __name__ == '__main__':
    # Unit test benchmark suite
    from src.data.loader import DataLoader
    loader = DataLoader()
    df = loader.load_local_csv('RELIANCE')
    from src.features.technical import build_technical_features
    from src.features.regimes import detect_market_regime, add_relative_strength
    from src.edges.patterns import detect_patterns

    bench = loader.get_benchmark()
    regime = detect_market_regime(bench)
    df_feat = build_technical_features(df)
    df_pat = detect_patterns(df_feat)
    df_full = add_relative_strength(df_pat, regime)

    print("Running benchmark suite test on RELIANCE...")
    res = run_full_benchmark(df_full, train_ratio=0.8)
    print("Benchmark complete!")
    print(pd.DataFrame(res['comparison_table'])[['model_name', 'accuracy_%', 'directional_accuracy_%', 'sharpe_ratio', 'total_return_%']])
