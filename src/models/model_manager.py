"""
Model Manager & Fast Inference Engine for QuantDesk
Handles thread-safe model caching, persistent checkpoint loading,
zero-copy tensor preparation, torch.inference_mode execution,
and 10-stage execution time profiling.
"""

import os
import sys
import time
import json
import logging
import threading
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch

project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.benchmark_suite import (
    HybridModel, PureLSTM, PureGRU, PureTransformer,
    LSTM_Transformer, GRU_Transformer, CNN_LSTM,
    run_full_benchmark, prepare_benchmark_dataset
)

MODEL_KEY_MAP = {
    'multi-input hybrid': 'hybrid',
    'hybrid deep learning model': 'hybrid',
    'hybrid model': 'hybrid',
    'hybrid': 'hybrid',
    'lstm': 'lstm',
    'pure lstm': 'lstm',
    'gru': 'gru',
    'pure gru': 'gru',
    'transformer': 'transformer',
    'pure transformer': 'transformer',
    'lstm + transformer': 'lstm_transformer',
    'lstm_transformer': 'lstm_transformer',
    'gru + transformer': 'gru_transformer',
    'gru_transformer': 'gru_transformer',
    'cnn + lstm': 'cnn_lstm',
    'cnn-lstm': 'cnn_lstm',
    'cnn_lstm': 'cnn_lstm',
}

def resolve_model_key(model_name: str) -> str:
    return MODEL_KEY_MAP.get((model_name or "hybrid").strip().lower(), "hybrid")

def _build_model_from_meta(model_key: str, ckpt: dict) -> torch.nn.Module:
    seq_f = ckpt['seq_features']
    tab_f = ckpt.get('tab_features', 17)
    if model_key == 'hybrid':
        return HybridModel(seq_features=seq_f, tab_features=tab_f, hidden_dim=ckpt.get('hidden_dim', 44))
    if model_key == 'lstm':
        return PureLSTM(input_dim=seq_f, hidden_dim=ckpt.get('hidden_dim', 40), num_layers=2)
    if model_key == 'gru':
        return PureGRU(input_dim=seq_f, hidden_dim=ckpt.get('hidden_dim', 40), num_layers=2)
    if model_key == 'transformer':
        return PureTransformer(input_dim=seq_f, d_model=ckpt.get('hidden_dim', 32), nhead=4, num_layers=2)
    if model_key == 'lstm_transformer':
        return LSTM_Transformer(input_dim=seq_f, hidden_dim=ckpt.get('hidden_dim', 32), nhead=2)
    if model_key == 'gru_transformer':
        return GRU_Transformer(input_dim=seq_f, hidden_dim=ckpt.get('hidden_dim', 32), nhead=2)
    if model_key == 'cnn_lstm':
        return CNN_LSTM(input_dim=seq_f, hidden_dim=ckpt.get('hidden_dim', 36), num_layers=2)
    return HybridModel(seq_features=seq_f, tab_features=tab_f, hidden_dim=ckpt.get('hidden_dim', 44))

logger = logging.getLogger("StockPred.ModelManager")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [ModelManager] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Base directories
MODELS_DIR = Path(project_root) / "data" / "models"
BENCHMARK_CACHE_DIR = Path(project_root) / "data" / "benchmark_cache"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Thread-safe in-memory model and benchmark storage
_MODEL_LOCK = threading.Lock()
_LOADED_MODELS: Dict[str, Dict[str, Any]] = {}
_BENCHMARK_MEM_CACHE: Dict[str, Dict[str, Any]] = {}

def get_device() -> torch.device:
    """Selects optimal device: CPU is preferred for small-batch single-stock inference."""
    return torch.device("cpu")

def _checkpoint_path(symbol: str, model_name: str = "hybrid") -> Path:
    clean_name = model_name.lower().replace(" ", "_").replace("-", "_")
    return MODELS_DIR / f"{symbol}_{clean_name}.pt"

def _benchmark_cache_path(symbol: str, train_ratio: float = 0.8) -> Path:
    return BENCHMARK_CACHE_DIR / f"{symbol}_{train_ratio}.json"

def load_persistent_benchmark_cache() -> int:
    """Loads all on-disk benchmark cache files into memory at startup."""
    count = 0
    try:
        for file in BENCHMARK_CACHE_DIR.glob("*.json"):
            key = file.stem
            try:
                with open(file, "r", encoding="utf-8") as f:
                    _BENCHMARK_MEM_CACHE[key] = json.load(f)
                    count += 1
            except Exception as e:
                logger.warning(f"Error loading cache file {file.name}: {e}")
        logger.info(f"Loaded {count} benchmark results from disk cache.")
    except Exception as e:
        logger.warning(f"Failed to scan benchmark cache directory: {e}")
    return count

def save_benchmark_cache(symbol: str, train_ratio: float, benchmark_res: dict):
    """Saves benchmark results to both in-memory cache and persistent JSON on disk."""
    key = f"{symbol}_{train_ratio}"
    _BENCHMARK_MEM_CACHE[key] = benchmark_res
    path = _benchmark_cache_path(symbol, train_ratio)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(benchmark_res, f, indent=2, ensure_ascii=False)
        logger.info(f"Persisted benchmark cache for {key} to {path.name}")
    except Exception as e:
        logger.warning(f"Failed to persist benchmark cache for {key}: {e}")

def get_cached_benchmark(symbol: str, train_ratio: float = 0.8) -> Optional[dict]:
    """Retrieves benchmark data from memory or disk cache without re-running training."""
    key = f"{symbol}_{train_ratio}"
    if key in _BENCHMARK_MEM_CACHE:
        return _BENCHMARK_MEM_CACHE[key]
    
    path = _benchmark_cache_path(symbol, train_ratio)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                res = json.load(f)
                _BENCHMARK_MEM_CACHE[key] = res
                return res
        except Exception as e:
            logger.warning(f"Failed reading cache file {path}: {e}")
    return None

def save_model_checkpoint(symbol: str, model: torch.nn.Module, dataset: dict, model_name: str = "hybrid"):
    """Saves trained PyTorch weights and normalization parameters to disk."""
    m_key = resolve_model_key(model_name)
    path = _checkpoint_path(symbol, m_key)
    try:
        seq_cols = dataset.get('seq_cols', [])
        tab_cols = dataset.get('tab_cols', [])
        hidden_dim = 44
        if m_key == 'hybrid':
            hidden_dim = model.gru.hidden_size
        elif m_key in ('lstm', 'cnn_lstm'):
            hidden_dim = model.lstm.hidden_size
        elif m_key == 'gru':
            hidden_dim = model.gru.hidden_size
        elif m_key == 'transformer':
            hidden_dim = model.proj.out_features
        elif m_key in ('lstm_transformer', 'gru_transformer'):
            hidden_dim = model.fc_ret.in_features
        
        checkpoint = {
            'symbol': symbol,
            'model_name': m_key,
            'state_dict': model.state_dict(),
            'seq_features': dataset['seq_features'],
            'tab_features': dataset['tab_features'],
            'hidden_dim': hidden_dim,
            'seq_cols': seq_cols,
            'tab_cols': tab_cols,
            'seq_mean': dataset.get('seq_mean', None),
            'seq_std': dataset.get('seq_std', None),
            'tab_mean': dataset.get('tab_mean', None),
            'tab_std': dataset.get('tab_std', None),
            'saved_at': time.time()
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved PyTorch checkpoint for {symbol} ({m_key}) to {path.name}")
    except Exception as e:
        logger.warning(f"Failed to save model checkpoint for {symbol} ({m_key}): {e}")

def get_or_load_model(symbol: str, model_name: str = "hybrid") -> Optional[Dict[str, Any]]:
    """
    Retrieves the model from thread-safe in-memory cache, or loads from checkpoint.
    Keeps model in eval() mode and readies it for inference_mode execution.
    """
    m_key = resolve_model_key(model_name)
    key = f"{symbol}_{m_key}"
    with _MODEL_LOCK:
        if key in _LOADED_MODELS:
            return _LOADED_MODELS[key]
        
        path = _checkpoint_path(symbol, m_key)
        if not path.exists():
            return None
        
        try:
            ckpt = torch.load(path, map_location=get_device(), weights_only=False)
            model = _build_model_from_meta(m_key, ckpt)
            model.load_state_dict(ckpt['state_dict'])
            model.eval()
            
            # Warm up with dummy forward pass
            with torch.inference_mode():
                dummy_seq = torch.zeros(1, 20, ckpt['seq_features'])
                if m_key == 'hybrid':
                    dummy_tab = torch.zeros(1, ckpt['tab_features'])
                    _ = model(dummy_seq, dummy_tab)
                else:
                    _ = model(dummy_seq)
            
            pack = {
                'model': model,
                'model_key': m_key,
                'metadata': ckpt,
                'device': get_device()
            }
            _LOADED_MODELS[key] = pack
            logger.info(f"Loaded and cached in-memory PyTorch model for {symbol} ({m_key})")
            return pack
        except Exception as e:
            logger.error(f"Failed to load checkpoint {path}: {e}")
            return None

def run_fast_inference(
    symbol: str,
    df_featured: pd.DataFrame,
    requested_model: str = "Multi-Input Hybrid",
    seq_len: int = 20
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """
    Executes high-performance forward inference for a stock with 10-stage profiling:
    1. Model loading
    2. Historical data loading
    3. Data preprocessing
    4. Feature engineering
    5. Normalization
    6. Tensor preparation
    7. Model inference
    8. Prediction postprocessing
    9. API response generation
    10. Total request execution time
    """
    timings = {}
    total_start = time.perf_counter()
    
    # Stage 1: Model loading / verification
    t0 = time.perf_counter()
    m_key = resolve_model_key(requested_model)
    model_pack = get_or_load_model(symbol, m_key)
    timings['model_loading_s'] = round(time.perf_counter() - t0, 5)
    
    # If checkpoint doesn't exist for requested architecture, return None (caller can fall back or rebuild)
    if model_pack is None:
        return None, timings

    meta = model_pack['metadata']
    model = model_pack['model']
    is_hybrid = (model_pack.get('model_key', m_key) == 'hybrid')
    seq_cols = meta['seq_cols']
    tab_cols = meta['tab_cols']
    
    # Stage 2: Historical data loading (already in df_featured)
    t0 = time.perf_counter()
    df = df_featured.sort_index()
    if len(df) < seq_len:
        logger.warning(f"Insufficient history for {symbol}: {len(df)} < {seq_len}")
        return None, timings
    timings['historical_data_loading_s'] = round(time.perf_counter() - t0, 5)
    
    # Stage 3: Data preprocessing
    t0 = time.perf_counter()
    clean_df = df.copy()
    clean_df[seq_cols] = clean_df[seq_cols].fillna(0)
    if is_hybrid:
        clean_df[tab_cols] = clean_df[tab_cols].fillna(0)
    timings['data_preprocessing_s'] = round(time.perf_counter() - t0, 5)
    
    # Stage 4: Feature engineering (already computed upstream in pipeline)
    t0 = time.perf_counter()
    req_cols = seq_cols + tab_cols if is_hybrid else seq_cols
    has_all_cols = all(c in clean_df.columns for c in req_cols)
    if not has_all_cols:
        return None, timings
    timings['feature_engineering_s'] = round(time.perf_counter() - t0, 5)
    
    # Stage 5: Normalization using saved training statistics (strict anti-leakage)
    t0 = time.perf_counter()
    seq_mean = pd.Series(meta['seq_mean'])
    seq_std = pd.Series(meta['seq_std'])
    df_seq_norm = (clean_df[seq_cols] - seq_mean) / seq_std
    if is_hybrid:
        tab_mean = pd.Series(meta['tab_mean'])
        tab_std = pd.Series(meta['tab_std'])
        df_tab_norm = (clean_df[tab_cols] - tab_mean) / tab_std
    timings['normalization_s'] = round(time.perf_counter() - t0, 5)
    
    # Stage 6: Tensor preparation
    t0 = time.perf_counter()
    latest_seq = df_seq_norm.values[-seq_len:].astype(np.float32)
    t_seq = torch.from_numpy(latest_seq).unsqueeze(0)  # (1, 20, seq_features)
    t_tab = None
    if is_hybrid:
        latest_tab = df_tab_norm.values[-1].astype(np.float32)
        t_tab = torch.from_numpy(latest_tab).unsqueeze(0)  # (1, tab_features)
    timings['tensor_preparation_s'] = round(time.perf_counter() - t0, 5)
    
    # Stage 7: Model inference
    t0 = time.perf_counter()
    with torch.inference_mode():
        if is_hybrid:
            p_ret, p_dir, p_var = model(t_seq, t_tab)
            var = float(p_var[0].item())
        else:
            p_ret, p_dir = model(t_seq)
            var = None
        raw_ret = float(p_ret[0].item())
        prob = float(torch.sigmoid(p_dir[0]).item())
    timings['model_inference_s'] = round(time.perf_counter() - t0, 5)
    
    # Stage 8: Prediction postprocessing
    t0 = time.perf_counter()
    pred_signal = "BUY" if prob >= 0.52 and raw_ret >= 0 else ("SELL" if prob < 0.45 or raw_ret < -0.02 else "HOLD")
    expected_ret_pct = round(raw_ret * 100, 2)
    confidence = int(min(98, max(50, abs(prob - 0.5) * 160 + 55)))
    timings['prediction_postprocessing_s'] = round(time.perf_counter() - t0, 5)
    
    # Stage 9: API response generation
    t0 = time.perf_counter()
    res_prediction = {
        'symbol': symbol,
        'prediction': pred_signal,
        'expected_return_%': expected_ret_pct,
        'probability': round(prob, 4),
        'confidence_%': confidence,
        'variance': round(var, 4) if var is not None else None,
        'variance_note': 'uncalibrated_head' if var is not None else None,
        'selected_model': requested_model,
        'model_key': m_key
    }
    timings['api_response_generation_s'] = round(time.perf_counter() - t0, 5)
    
    # Stage 10: Total request execution time
    total_s = time.perf_counter() - total_start
    timings['total_request_execution_time_s'] = round(total_s, 5)
    timings['total_elapsed_ms'] = round(total_s * 1000.0, 2)
    
    # Log structured profiling
    logger.info(
        f"Inference Profile for {symbol} | "
        f"Load: {timings['model_loading_s']*1000:.2f}ms | "
        f"Prep: {(timings['data_preprocessing_s'] + timings['tensor_preparation_s'])*1000:.2f}ms | "
        f"Infer: {timings['model_inference_s']*1000:.2f}ms | "
        f"Total: {timings['total_request_execution_time_s']*1000:.2f}ms"
    )
    
    return res_prediction, timings
