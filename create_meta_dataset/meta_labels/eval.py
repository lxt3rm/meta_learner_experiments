from __future__ import annotations

import numpy as np
import optuna

from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score

from .cv import Split

def make_scaled_estimator(base_estimator):
    """
    Wraps the base_estimator with MinMaxScalar
    """
    return make_pipeline(MinMaxScaler(), base_estimator)

def eval_r2_on_splits(estimator,
                      X: np.ndarray,
                      y: np.ndarray,
                      splits: list[Split],
                      trial: optuna.Trial | None = None,
                      ) -> tuple[float, np.ndarray]:
    """
    Evaluate the estimator using the provided splits i.e. the list of (train_idx, test_idx)

    Args:
        estimator:
            The candidate algorithm used e.g. knn
        X: np.ndarray
            The features
        y: np.ndarray
            The target values
        splits:
            The list of (train_idx, test_idx) splits
        trail:
            if trial is provided, reports intermediate mean and support pruning (Optuna)
    
    Returns:
        (mean_r2, fold_r2s) i.e. the mean_r2 across all splits and the list of r2 values for each split
    """
    scores = []

    for i, (train_idx, test_idx) in enumerate(splits):
        model = clone(estimator)
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        scores.append(r2)

        if trial is not None:
            intermediate_value = float(np.mean(scores))
            trial.report(intermediate_value, step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()
            
    r2_scores = np.asarray(scores, dtype=np.float64)

    return float(r2_scores.mean()), r2_scores


