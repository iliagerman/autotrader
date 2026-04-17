"""
Temporary grid-search runner for intraday LightGBM regularization.

Wraps the canonical train_and_predict from train.py, swapping reg_alpha /
reg_lambda. Reports CV score for each combination so we can identify the
local optimum on the *current* dataset (which has shifted since exp008
was found on April-3 data).

Run from intraday/: ../.venv/bin/python grid_search.py
"""
from __future__ import annotations

import itertools
import logging
import time

import numpy as np
import lightgbm as lgb

import train as train_module
from prepare import evaluate_cross_validated, load_all_data

logging.basicConfig(level=logging.WARNING, format="%(message)s")


def make_train_and_predict(reg_alpha: float, reg_lambda: float):
    """Return a train_and_predict closure with custom reg params."""
    compute_features = train_module.compute_features
    get_feature_columns = train_module.get_feature_columns

    def train_and_predict(train_raw, val_raw):
        train_feat = compute_features(train_raw)
        val_feat = compute_features(val_raw)
        fc = [c for c in get_feature_columns() if c in train_feat.columns]
        tc = train_feat.dropna(subset=fc)
        vc = val_feat.dropna(subset=fc)
        if len(tc) < 50 or len(vc) < 10:
            return np.zeros(len(val_raw)), np.zeros(len(val_raw))
        tX = np.nan_to_num(tc[fc].values.astype(np.float32))
        ty = ((tc["target"].values + 1) / 2).astype(int)
        vX = np.nan_to_num(vc[fc].values.astype(np.float32))
        model = lgb.LGBMClassifier(
            n_estimators=450, max_depth=3, num_leaves=8, min_child_samples=20,
            reg_alpha=reg_alpha, reg_lambda=reg_lambda, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.7, colsample_bynode=0.8,
            random_state=42, verbosity=-1,
        )
        model.fit(tX, ty)
        vp = model.predict_proba(vX)[:, 1]
        preds = np.where(vp > 0.5, 1, -1)
        confs = np.abs(vp - 0.5) * 2
        tod = vc["time_of_day"].values if "time_of_day" in vc.columns else np.full(len(vc), 0.5)
        thresholds = np.where(tod > 0.5, 0.015, 0.04)
        uvxy = np.abs(vc["uvxy_spike"].values) if "uvxy_spike" in vc.columns else np.zeros(len(vc))
        thresholds = np.where(uvxy > 0.01, np.maximum(thresholds - 0.015, 0.01), thresholds)
        vix = vc["vix_level"].values if "vix_level" in vc.columns else np.full(len(vc), 20.0)
        thresholds = np.where(vix > 22, np.maximum(thresholds - 0.005, 0.005), thresholds)
        confs = np.where(confs >= thresholds, confs, 0.0)
        fp = np.zeros(len(val_raw))
        fc2 = np.zeros(len(val_raw))
        for i, idx in enumerate(vc.index[:len(preds)]):
            if idx < len(fp):
                fp[idx] = preds[i]
                fc2[idx] = confs[i]
        return fp, fc2

    return train_and_predict


def main():
    print("Loading data once...")
    all_data = load_all_data()
    print(f"Data: {len(all_data)} bars\n")

    alphas = [0.75, 1.0, 1.25, 1.5, 1.75]
    lambdas = [3.0, 3.5, 4.0, 4.5, 5.0]
    print(f"Sweeping reg_alpha={alphas} x reg_lambda={lambdas} = {len(alphas) * len(lambdas)} runs")
    print(f"{'alpha':>6} {'lambda':>7} {'score':>10} {'profit':>10} {'sharpe':>7} {'win_rt':>7} {'trades':>7} {'dd':>7} {'time':>5}")

    results = []
    for alpha, lam in itertools.product(alphas, lambdas):
        t0 = time.time()
        fn = make_train_and_predict(alpha, lam)
        result = evaluate_cross_validated(fn, all_data, bankroll=10000.0)
        elapsed = time.time() - t0
        score = result["score"]
        results.append((alpha, lam, score, result["net_profit"], result["sharpe_ratio"],
                        result["win_rate"], result["num_trades"], result["max_drawdown"], elapsed))
        print(f"{alpha:>6.2f} {lam:>7.2f} {score:>10.2f} {result['net_profit']:>10.2f} "
              f"{result['sharpe_ratio']:>7.4f} {result['win_rate']:>7.4f} "
              f"{result['num_trades']:>7d} {result['max_drawdown']:>7.4f} {elapsed:>5.1f}s")

    print("\nBest 5 by score:")
    for r in sorted(results, key=lambda x: -x[2])[:5]:
        print(f"  alpha={r[0]:.2f} lambda={r[1]:.2f}: score={r[2]:.2f} profit=${r[3]:.0f} "
              f"sharpe={r[4]:.3f} win={r[5]:.3f} trades={r[6]}")

    baseline = next((r for r in results if r[0] == 2.0 and r[1] == 4.0), None)
    if baseline:
        print(f"\nBaseline (alpha=2, lambda=4): score={baseline[2]:.2f}")


if __name__ == "__main__":
    main()
