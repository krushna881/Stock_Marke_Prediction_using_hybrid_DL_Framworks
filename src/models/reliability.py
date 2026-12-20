"""
Model Reliability, Probability Calibration, Classical Baselines & Multi-Seed Evaluation Engine.
Provides:
1. Probability calibration diagnostics (Brier score, ECE, MCE, reliability bins, validation temperature scaling)
2. Fair comparison against classical ML & rule baselines (Majority-Class, Ridge+LogReg, Random Forest, Dual-EMA)
3. Multi-seed stability evaluation (mean, sample std, min, max) for HybridModel
"""
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import optimize
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.benchmark_suite import (
    HybridModel,
    prepare_benchmark_dataset,
    compute_model_metrics,
    compute_calibration_metrics,
    train_torch_model,
    _set_seed,
)


def evaluate_probability_calibration(y_true_dir: np.ndarray, y_pred_prob: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """
    Computes Brier score, Expected Calibration Error (ECE), Maximum Calibration Error (MCE),
    base vs predicted positive rates, and per-bin reliability summary.
    """
    y_true = np.asarray(y_true_dir, dtype=np.float64)
    probs = np.clip(np.asarray(y_pred_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_true) == 0:
        return {'brier_score': 0.25, 'ece': 0.0, 'mce': 0.0, 'bins': []}

    base_metrics = compute_calibration_metrics(y_true, probs, n_bins=n_bins)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    mce = 0.0
    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (probs >= bin_edges[b]) & (probs < bin_edges[b + 1])
        else:
            mask = (probs >= bin_edges[b]) & (probs <= bin_edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(probs[mask]))
            emp_rate = float(np.mean(y_true[mask]))
            gap = abs(emp_rate - avg_conf)
            mce = max(mce, gap)
            bins.append({
                'bin': f"{bin_edges[b]:.1f}-{bin_edges[b+1]:.1f}",
                'count': cnt,
                'avg_confidence': round(avg_conf, 4),
                'empirical_pos_rate': round(emp_rate, 4),
                'abs_error': round(gap, 4),
            })

    return {
        'brier_score': base_metrics['brier_score'],
        'ece': base_metrics['ece'],
        'mce': round(float(mce), 4),
        'true_positive_rate_%': round(float(np.mean(y_true) * 100), 1),
        'pred_positive_rate_%': round(float(np.mean(probs >= 0.5) * 100), 1),
        'mean_predicted_prob': round(float(np.mean(probs)), 4),
        'bins': bins,
    }


def fit_temperature_scaling(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    """
    Fits a single scalar temperature T > 0 on chronological validation logits
    to minimize binary cross-entropy (NLL) without touching the test partition.
    """
    logits = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=np.float64)
    if len(logits) < 10:
        return 1.0

    def nll(temp: float) -> float:
        scaled = logits / max(temp, 1e-3)
        # Numerically stable softplus BCE
        loss = np.maximum(scaled, 0.0) - scaled * targets + np.log1p(np.exp(-np.abs(scaled)))
        return float(np.mean(loss))

    res = optimize.minimize_scalar(nll, bounds=(0.25, 5.0), method='bounded')
    return round(float(res.x), 4) if res.success else 1.0


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Applies fitted temperature scaling and returns calibrated probabilities."""
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-3)
    return 1.0 / (1.0 + np.exp(-np.clip(scaled, -30.0, 30.0)))


def evaluate_classical_baselines(data: Dict[str, Any], transaction_cost: float = 0.001) -> List[Dict[str, Any]]:
    """
    Evaluates non-deep-learning baseline models on the exact same embargoed chronological dataset:
    1. Majority-Class / Persistence Baseline
    2. Ridge Regression + Logistic Regression (Linear Baseline)
    3. Random Forest Regressor + Classifier (Tree Ensemble Baseline)
    4. Dual-EMA Rule Proxy (Dist_EMA_21 > 0 trend rule)
    """
    X_tr_flat = np.hstack([data['X_seq_train'][:, -1, :], data['X_tab_train']])
    X_te_flat = np.hstack([data['X_seq_test'][:, -1, :], data['X_tab_test']])
    y_ret_tr, y_dir_tr = data['y_ret_train'], data['y_dir_train']
    y_ret_te, y_dir_te = data['y_ret_test'], data['y_dir_test']

    baselines = []

    # 1. Majority-Class / Mean Return Persistence Baseline
    maj_prob_val = 0.55 if float(np.mean(y_dir_tr)) >= 0.5 else 0.45
    mean_ret_val = float(np.mean(y_ret_tr))
    p_maj = np.full(len(y_dir_te), maj_prob_val, dtype=np.float32)
    r_maj = np.full(len(y_ret_te), mean_ret_val, dtype=np.float32)
    m_maj = compute_model_metrics(y_ret_te, y_dir_te, r_maj, p_maj, transaction_cost)
    m_maj['model_name'] = 'Majority Persistence'
    m_maj['model_group'] = 'Classical Baseline'
    baselines.append(m_maj)

    # 2. Ridge + Logistic Regression
    ridge = Ridge(alpha=10.0)
    logreg = LogisticRegression(max_iter=1000, C=0.5, random_state=42)
    ridge.fit(X_tr_flat, y_ret_tr)
    logreg.fit(X_tr_flat, y_dir_tr.astype(int))
    r_lin = ridge.predict(X_te_flat)
    p_lin = logreg.predict_proba(X_te_flat)[:, 1]
    m_lin = compute_model_metrics(y_ret_te, y_dir_te, r_lin, p_lin, transaction_cost)
    m_lin['model_name'] = 'Ridge + LogisticReg'
    m_lin['model_group'] = 'Classical Baseline'
    baselines.append(m_lin)

    # 3. Random Forest
    rf_reg = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=1)
    rf_clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, n_jobs=1)
    rf_reg.fit(X_tr_flat, y_ret_tr)
    rf_clf.fit(X_tr_flat, y_dir_tr.astype(int))
    r_rf = rf_reg.predict(X_te_flat)
    p_rf = rf_clf.predict_proba(X_te_flat)[:, 1]
    m_rf = compute_model_metrics(y_ret_te, y_dir_te, r_rf, p_rf, transaction_cost)
    m_rf['model_name'] = 'Random Forest'
    m_rf['model_group'] = 'Classical Baseline'
    baselines.append(m_rf)

    # 4. Trend-Following Proxy (Normalized Dist_EMA_21 > -train_mean/std -> raw Dist_EMA_21 > 0)
    tab_cols = data.get('tab_cols', [])
    if 'Dist_EMA_21' in tab_cols:
        idx_ema = tab_cols.index('Dist_EMA_21')
        ema_mean = float(data['tab_mean']['Dist_EMA_21'])
        ema_std = float(data['tab_std']['Dist_EMA_21'])
        raw_dist_ema = data['X_tab_test'][:, idx_ema] * ema_std + ema_mean
        p_ema = np.where(raw_dist_ema > 0.0, 0.60, 0.40).astype(np.float32)
        r_ema = np.where(raw_dist_ema > 0.0, 0.005, -0.005).astype(np.float32)
        m_ema = compute_model_metrics(y_ret_te, y_dir_te, r_ema, p_ema, transaction_cost)
        m_ema['model_name'] = 'EMA Trend Rule'
        m_ema['model_group'] = 'Classical Baseline'
        baselines.append(m_ema)

    return baselines


def run_multi_seed_evaluation(
    df: pd.DataFrame,
    seeds: Tuple[int, ...] = (42, 101, 202),
    train_ratio: float = 0.8,
    epochs: int = 16,
    transaction_cost: float = 0.001,
) -> Dict[str, Any]:
    """
    Runs HybridModel across multiple independent random seeds on the exact same
    chronological split (with chronological validation temperature scaling) and
    reports mean +/- sample std, calibration metrics, and classical baseline comparison.
    """
    data = prepare_benchmark_dataset(df, seq_len=20, horizon=5, train_ratio=train_ratio, include_sentiment=False)
    baselines = evaluate_classical_baselines(data, transaction_cost=transaction_cost)

    # Carve last 15% of training partition chronologically for calibration temperature fitting
    n_tr = len(data['X_seq_train'])
    val_split = max(20, int(n_tr * 0.85))
    embargo = 5
    tr_end = max(10, val_split - embargo)

    seed_runs = []
    for seed in seeds:
        _set_seed(seed)
        model = HybridModel(seq_features=data['seq_features'], tab_features=data['tab_features'], hidden_dim=44)
        train_torch_model(
            model,
            data['X_seq_train'][:tr_end],
            data['y_ret_train'][:tr_end],
            data['y_dir_train'][:tr_end],
            epochs=epochs,
            is_hybrid=True,
            X_tab_train=data['X_tab_train'][:tr_end],
        )

        with torch.inference_mode():
            _, val_logits, _ = model(
                torch.FloatTensor(data['X_seq_train'][val_split:]),
                torch.FloatTensor(data['X_tab_train'][val_split:]),
            )
            p_ret_te, p_logits_te, _ = model(
                torch.FloatTensor(data['X_seq_test']),
                torch.FloatTensor(data['X_tab_test']),
            )

        temp = fit_temperature_scaling(val_logits.numpy(), data['y_dir_train'][val_split:])
        raw_prob = torch.sigmoid(p_logits_te).numpy()
        cal_prob = apply_temperature_scaling(p_logits_te.numpy(), temp)

        m_raw = compute_model_metrics(data['y_ret_test'], data['y_dir_test'], p_ret_te.numpy(), raw_prob, transaction_cost)
        cal_raw = evaluate_probability_calibration(data['y_dir_test'], raw_prob)
        cal_scaled = evaluate_probability_calibration(data['y_dir_test'], cal_prob)

        m_raw['seed'] = seed
        m_raw['temperature'] = temp
        m_raw['raw_brier'] = cal_raw['brier_score']
        m_raw['calibrated_brier'] = cal_scaled['brier_score']
        m_raw['raw_ece'] = cal_raw['ece']
        m_raw['calibrated_ece'] = cal_scaled['ece']
        seed_runs.append(m_raw)

    keys = ['accuracy_%', 'directional_accuracy_%', 'total_return_%', 'sharpe_ratio', 'win_rate_%', 'max_drawdown_%', 'raw_brier', 'raw_ece', 'calibrated_brier', 'calibrated_ece']
    summary = {}
    for k in keys:
        vals = [float(r[k]) for r in seed_runs]
        summary[k] = {
            'mean': round(float(np.mean(vals)), 4),
            'std': round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            'min': round(float(np.min(vals)), 4),
            'max': round(float(np.max(vals)), 4),
        }

    return {
        'seeds': list(seeds),
        'seed_runs': seed_runs,
        'summary': summary,
        'classical_baselines': baselines,
        'train_samples': tr_end,
        'val_calibration_samples': n_tr - val_split,
        'test_samples': len(data['X_seq_test']),
    }
