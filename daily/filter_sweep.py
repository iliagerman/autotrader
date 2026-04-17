"""
Daily filter-threshold sweep. The daily model has 4 veto filters that zero
out confidence when certain "extreme" conditions hit. Their constants were
tuned on older data; this sweep checks whether the current optimum has drifted.

Filters (in current train.py):
  - gap_continuation: skip if |gap| > 0.002 * clip(vix/20, 0.5, 2.0)
  - zscore_extreme:   skip if |zscore_20d| > 2.0
  - bollinger_extreme: skip if bollinger_position > 0.9 (or < 0.1)
  - vix_crisis_dampen: if vix > 30, multiply confidence by 0.5

Run: ../.venv/bin/python filter_sweep.py  (from daily/)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import train as train_module
from prepare import evaluate_cross_validated, load_all_data


@dataclass
class FilterConfig:
    name: str
    gap_multiplier: float = 0.002   # None or float; None = disabled
    zscore_threshold: float = 2.0   # inf = disabled
    boll_upper: float = 0.9         # >=1.0 effectively disables for bullish (+1 never)
    boll_lower: float = 0.1         # <=0.0 effectively disables for bearish
    vix_dampen_threshold: float = 30.0  # inf = disabled
    vix_dampen_factor: float = 0.5  # 1.0 = disabled


def make_train_and_predict(cfg: FilterConfig):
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
        train_X = train_X + rng.randn(*train_X.shape) * 0.02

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
            params = {"C": 0.022, "penalty": "l2", "solver": "lbfgs", "max_iter": 1000, "random_state": 42}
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

        # ─── parameterized filters ───
        if cfg.gap_multiplier is not None:
            gap_threshold = cfg.gap_multiplier * np.clip(val_vix / 20.0, 0.5, 2.0)
            gap_continuation = (val_gaps > gap_threshold) & (predictions > 0) | (val_gaps < -gap_threshold) & (predictions < 0)
            confidences = np.where(gap_continuation, 0.0, confidences)

        if np.isfinite(cfg.zscore_threshold):
            val_zscore = val_clean["zscore_20d"].values[:len(predictions)]
            zscore_extreme = (val_zscore > cfg.zscore_threshold) & (predictions > 0) | (val_zscore < -cfg.zscore_threshold) & (predictions < 0)
            confidences = np.where(zscore_extreme, 0.0, confidences)

        if cfg.boll_upper < 10.0 or cfg.boll_lower > -10.0:  # not fully disabled
            val_boll = val_clean["bollinger_position"].values[:len(predictions)]
            boll_extreme = (val_boll > cfg.boll_upper) & (predictions > 0) | (val_boll < cfg.boll_lower) & (predictions < 0)
            confidences = np.where(boll_extreme, 0.0, confidences)

        if np.isfinite(cfg.vix_dampen_threshold) and cfg.vix_dampen_factor < 1.0:
            high_vix = val_vix > cfg.vix_dampen_threshold
            confidences = np.where(high_vix, confidences * cfg.vix_dampen_factor, confidences)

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

    # Phase 1: baseline + filter-ablation (disable each individually + all)
    configs = [
        FilterConfig("baseline (current)"),
        FilterConfig("disable gap", gap_multiplier=None),
        FilterConfig("disable zscore", zscore_threshold=float("inf")),
        FilterConfig("disable bollinger", boll_upper=10.0, boll_lower=-10.0),
        FilterConfig("disable vix-dampen", vix_dampen_threshold=float("inf"), vix_dampen_factor=1.0),
        FilterConfig("disable ALL", gap_multiplier=None, zscore_threshold=float("inf"),
                     boll_upper=10.0, boll_lower=-10.0, vix_dampen_threshold=float("inf"), vix_dampen_factor=1.0),
        # Variations on thresholds:
        FilterConfig("boll 0.95",  boll_upper=0.95, boll_lower=0.05),
        FilterConfig("boll 1.00",  boll_upper=1.00, boll_lower=0.00),
        FilterConfig("zscore 1.5", zscore_threshold=1.5),
        FilterConfig("zscore 2.5", zscore_threshold=2.5),
        FilterConfig("zscore 3.0", zscore_threshold=3.0),
        FilterConfig("gap x0.75",  gap_multiplier=0.0015),
        FilterConfig("gap x1.5",   gap_multiplier=0.003),
        FilterConfig("gap x2.0",   gap_multiplier=0.004),
        FilterConfig("vix-dampen 35", vix_dampen_threshold=35.0),
        FilterConfig("vix-dampen 40", vix_dampen_threshold=40.0),
        # Combined candidates:
        FilterConfig("boll 0.95 + zs 2.5", boll_upper=0.95, boll_lower=0.05, zscore_threshold=2.5),
        FilterConfig("boll 1.00 + zs 2.5", boll_upper=1.00, boll_lower=0.00, zscore_threshold=2.5),
        FilterConfig("boll 1.00 + zs 3.0 + gap 0.003", boll_upper=1.00, boll_lower=0.00, zscore_threshold=3.0, gap_multiplier=0.003),
    ]

    print(f"Running {len(configs)} configs")
    print(f"{'config':40s} {'score':>10} {'profit':>10} {'sharpe':>7} {'win_rt':>7} {'trades':>6} {'dd':>7} {'time':>5}")

    results = []
    for cfg in configs:
        t0 = time.time()
        fn = make_train_and_predict(cfg)
        result = evaluate_cross_validated(fn, all_data, bankroll=10000.0)
        elapsed = time.time() - t0
        results.append((cfg.name, result, elapsed))
        print(f"{cfg.name:40s} {result['score']:>10.2f} {result['net_profit']:>10.2f} "
              f"{result['sharpe_ratio']:>7.4f} {result['win_rate']:>7.4f} "
              f"{result['num_trades']:>6d} {result['max_drawdown']:>7.4f} {elapsed:>5.1f}s")

    print("\nTop 5 by score:")
    top = sorted(results, key=lambda x: -x[1]["score"])[:5]
    for name, r, _ in top:
        print(f"  {name:40s} score={r['score']:.2f} profit=${r['net_profit']:,.0f} "
              f"sharpe={r['sharpe_ratio']:.3f} win={r['win_rate']:.3f} trades={r['num_trades']} dd={r['max_drawdown']:.3f}")


if __name__ == "__main__":
    main()
