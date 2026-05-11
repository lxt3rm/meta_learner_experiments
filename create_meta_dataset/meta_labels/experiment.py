from __future__ import annotations
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .cv import make_repeated_splits
from .models import ALGOS
from .eval import eval_r2_on_splits, make_scaled_estimator
from .tune import TuningConfig, tune_algo
from .labels import compute_multilabel_summary


@dataclass(frozen=True)
class CVConfig:
    k: int = 10
    repeats: int = 10
    seed: int = 11


@dataclass(frozen=True)
class ExperimentConfig:
    inner: CVConfig = CVConfig(k=10, repeats=1, seed=11)
    outer: CVConfig = CVConfig(k=10, repeats=10, seed=11)
    tuning: TuningConfig = TuningConfig(
        n_trials=100,
        timeout=600,
        n_startup_trials=10,
        n_warmup_steps=3,
        seed=11,
    )
    algo_names: tuple[str, ...] = ("knn", "lr", "lasso", "ridge", "elasticnet")
    alpha: float = 0.05


@dataclass(frozen=True)
class DatasetExperimentResult:
    perf_df: pd.DataFrame
    params_log: dict[str, dict[str, Any]]
    avg_r2: dict[str, float]
    meta_labels: dict[str, int]
    avg_ranks: dict[str, float]
    friedman_stat: float
    friedman_p_value: float
    critical_distance: float | None
    significant: bool


def run_dataset_experiment(
    X: np.ndarray,
    y: np.ndarray,
    cfg: ExperimentConfig,
) -> DatasetExperimentResult:
    """
    Run the full meta-label experiment for one dataset:
      1. Build inner/outer repeated TSCV splits
      2. Tune each algorithm on the inner splits
      3. Evaluate tuned estimator on the outer splits
      4. Compute average outer-CV R^2 (regression meta-labels)
      5. Compute binary statistical multi-labels using Friedman + Nemenyi CD

    Returns
    -------
    DatasetExperimentResult
    """
    splits_inner = make_repeated_splits(
        y,
        k=cfg.inner.k,
        repeats=cfg.inner.repeats,
        seed=cfg.inner.seed,
    )
    splits_outer = make_repeated_splits(
        y,
        k=cfg.outer.k,
        repeats=cfg.outer.repeats,
        seed=cfg.outer.seed,
    )

    perf_cols: list[str] = []
    perf_matrix: list[np.ndarray] = []
    params_log: dict[str, dict[str, Any]] = {}

    for algo_name in cfg.algo_names:
        if algo_name not in ALGOS:
            raise ValueError(f"Unknown algo: {algo_name}. Known algos: {list(ALGOS.keys())}")

        spec = ALGOS[algo_name]

        # Tune on inner CV
        if spec.tune:
            best_params, _best_value, _study = tune_algo(spec, X, y, splits_inner, cfg.tuning)
            params_log[algo_name] = best_params
        else:
            best_params = {}
            params_log[algo_name] = {}

        # Evaluate tuned/default estimator on outer CV
        base = spec.build(best_params, cfg.tuning.seed)
        est = make_scaled_estimator(base)
        mean_r2, fold_r2s = eval_r2_on_splits(est, X, y, splits_outer, trial=None)

        perf_cols.append(algo_name)
        perf_matrix.append(fold_r2s)

    perf_arr = np.column_stack(perf_matrix)
    perf_df = pd.DataFrame(perf_arr, columns=perf_cols)

    avg_r2_series = perf_df.mean(axis=0)
    avg_r2 = {k: float(v) for k, v in avg_r2_series.to_dict().items()}

    label_summary = compute_multilabel_summary(perf_df, alpha=cfg.alpha, higher_is_better=True)

    return DatasetExperimentResult(
        perf_df=perf_df,
        params_log=params_log,
        avg_r2=avg_r2,
        meta_labels=label_summary.meta_labels,
        avg_ranks=label_summary.avg_ranks,
        friedman_stat=label_summary.friedman_stat,
        friedman_p_value=label_summary.friedman_p_value,
        critical_distance=label_summary.critical_distance,
        significant=label_summary.significant,
    )