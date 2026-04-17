"""
Daily LogReg regularization sweep. Wraps train_and_predict from train.py
with custom C and noise_scale, runs the same 5-fold walk-forward CV harness,
reports score per combination.

Run from daily/: ../.venv/bin/python grid_search.py
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import train as train_module
from prepare import evaluate_cross_validated, load_all_data


def make_train_and_predict(C: float, noise_scale: float):
    """Wrap train_and_predict with custom C and noise_scale."""
    compute_features = train_module.compute_features
    compute_hourly_features = train_module.compute_hourly_features
    get_feature_columns = train_module.get_feature_columns
    CONFIDENCE_THRESHOLD = train_module.CONFIDENCE_THRESHOLD

    def train_and_predict(train_raw, val_raw, hour: int = 10):
        hourly = hour > 10
        n_train = len(train_raw)
        combined = pd.concat([train_raw, val_raw], ignore_index=True)
        combined_featured = compute_features(combined)
        if hourly:
            combined_featured = compute_hourly_features(combined_featured, hour)
            train_hourly = compute_hourly_features(combined_featured.iloc[:n_train].copy(), 10)
            val_hourly = compute_hourly_features(combined_featured.iloc[n_train:].copy(), hour)
            combined_featured = pd.concat([train_hourly, val_hourly], ignore_index=True)
        train_featured = combined_featured.iloc[:n_train].copy()
        val_featured = combined_featured.iloc[n_train:].reset_index(drop=True)
        feature_cols = get_feature_columns(hourly=hourly)
        feature_cols = [c for c in feature_cols if c in train_featured.columns]
        train_clean = train_featured.dropna(subset=feature_cols)
        val_clean = val_featured.dropna(subset=feature_cols)
        if len(train_clean) < 50 or len(val_clean) < 1:
            return np.zeros(len(val_raw)), np.zeros(len(val_raw))
        train_X = np.nan_to_num(train_clean[feature_cols].values.astype(np.float32))
        train_y = ((train_clean["target"].values + 1) / 2).astype(int)
        val_X = np.nan_to_num(val_clean[feature_cols].values.astype(np.float32))
        scaler = StandardScaler()
        train_X = scaler.fit_transform(train_X)
        val_X = scaler.transform(val_X)
        rng = np.random.RandomState(42)
        train_X = train_X + rng.randn(*train_X.shape) * noise_scale

        n_base = 15
        feature_subsets = [
            [0, 1, 2, 3, 4, 7, 10, 11, 12, 13, 14],
            [0, 3, 5, 6, 7, 8, 9],
            [0, 1, 2, 5, 6, 7, 10],
        ]
        if hourly:
            hourly_indices = list(range(n_base, len(feature_cols)))
            feature_subsets = [s + hourly_indices for s in feature_subsets]

        all_proba = []
        for subset_idx in feature_subsets:
            valid_idx_sub = [i for i in subset_idx if i < train_X.shape[1]]
            params = {"C": C, "penalty": "l2", "solver": "lbfgs", "max_iter": 1000, "random_state": 42}
            m = LogisticRegression(**params)
            m.fit(train_X[:, valid_idx_sub], train_y)
            all_proba.append(m.predict_proba(val_X[:, valid_idx_sub])[:, 1])
        val_proba = np.mean(all_proba, axis=0)
        proba_std = np.std(all_proba, axis=0)
        predictions = np.where(val_proba > 0.5, 1, -1)
        raw_conf = np.abs(val_proba - 0.5) * 2
        agreement_factor = np.clip(1.0 - proba_std * 10, 0.0, 1.0)
        confidences = raw_conf * agreement_factor
        confidences = np.where(confidences >= CONFIDENCE_THRESHOLD, confidences, 0.0)

        val_gaps = val_clean["gap"].values[:len(predictions)]
        val_vix = val_clean["vix"].values[:len(predictions)]
        gap_threshold = 0.002 * np.clip(val_vix / 20.0, 0.5, 2.0)
        gap_continuation = (val_gaps > gap_threshold) & (predictions > 0) | (val_gaps < -gap_threshold) & (predictions < 0)
        confidences = np.where(gap_continuation, 0.0, confidences)
        val_zscore = val_clean["zscore_20d"].values[:len(predictions)]
        zscore_extreme = (val_zscore > 2.0) & (predictions > 0) | (val_zscore < -2.0) & (predictions < 0)
        confidences = np.where(zscore_extreme, 0.0, confidences)
        val_boll = val_clean["bollinger_position"].values[:len(predictions)]
        boll_extreme = (val_boll > 0.9) & (predictions > 0) | (val_boll < 0.1) & (predictions < 0)
        confidences = np.where(boll_extreme, 0.0, confidences)
        high_vix = val_vix > 30
        confidences = np.where(high_vix, confidences * 0.5, confidences)

        full_preds = np.zeros(len(val_raw))
        full_confs = np.zeros(len(val_raw))
        valid_idx = val_clean.index[:len(predictions)]
        for i, idx in enumerate(valid_idx):
            if idx < len(full_preds):
                full_preds[idx] = predictions[i]
                full_confs[idx] = confidences[i]
        return full_preds, full_confs

    return train_and_predict


def main():
    print("Loading data once...")
    all_data = load_all_data()
    print(f"Data: {len(all_data)} rows\n")

    Cs = [0.010, 0.015, 0.018, 0.022, 0.025, 0.030, 0.035, 0.045]
    noises = [0.015, 0.020, 0.025]
    print(f"Sweeping C={Cs} x noise={noises} = {len(Cs) * len(noises)} runs")
    print(f"{'C':>6} {'noise':>6} {'score':>10} {'profit':>10} {'sharpe':>7} {'win_rt':>7} {'trades':>7} {'dd':>7} {'time':>5}")

    results = []
    for C, noise in itertools.product(Cs, noises):
        t0 = time.time()
        fn = make_train_and_predict(C, noise)
        result = evaluate_cross_validated(fn, all_data, bankroll=10000.0)
        elapsed = time.time() - t0
        score = result["score"]
        results.append((C, noise, score, result["net_profit"], result["sharpe_ratio"],
                        result["win_rate"], result["num_trades"], result["max_drawdown"], elapsed))
        print(f"{C:>6.3f} {noise:>6.3f} {score:>10.2f} {result['net_profit']:>10.2f} "
              f"{result['sharpe_ratio']:>7.4f} {result['win_rate']:>7.4f} "
              f"{result['num_trades']:>7d} {result['max_drawdown']:>7.4f} {elapsed:>5.1f}s")

    print("\nBest 5 by score:")
    for r in sorted(results, key=lambda x: -x[2])[:5]:
        print(f"  C={r[0]:.3f} noise={r[1]:.3f}: score={r[2]:.2f} profit=${r[3]:,.0f} "
              f"sharpe={r[4]:.3f} win={r[5]:.3f} trades={r[6]}")

    baseline = next((r for r in results if abs(r[0] - 0.022) < 1e-9 and abs(r[1] - 0.020) < 1e-9), None)
    if baseline:
        print(f"\nBaseline (C=0.022, noise=0.020): score={baseline[2]:.2f}")


if __name__ == "__main__":
    main()
