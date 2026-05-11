from __future__ import annotations
from dataclasses import dataclass
from typing import Any

import optuna
import numpy as np

from .models import AlgoSpec
from .eval import make_scaled_estimator, eval_r2_on_splits
from .cv import Split

@dataclass(frozen=True)
class TuningConfig:
    """
    Configuration of Optuna Hyperparameter tuning

    n_trials: int
        How many hyperparameter settings Optuna will try 
        Bigger = potnentially better params, but slower
    timeout: int
        Hard time cap for tuning for per study i.e. study stops in (timeout) seconds
    seed: int
        Seed for reproducibility
    n_startup_trials: int
        For MedianPruner, Optuna won't prune untill it has at least this many finished trials to compare
    n_warmup_steps: int
        A "step" = A fold in our CV
        This means: don't prune a trial until it has reported at least n_warmup_steps intermediate results
        Helps avoid pruning becasue first few folds were noisy
    study_name:
        Optuna study name
    storage:
        Where Optuna saves the study
    direction:
        Whether Optuna should maximise or minimise the objective
        For R^2, we want to maximise
    """
    n_trials: int = 100
    timeout: int = 600
    seed: int = 11
    n_startup_trials: int = 10
    n_warmup_steps: int = 3
    study_name: str | None = None
    storage: str | None = None
    direction: str = "maximize"

def tune_algo(spec: AlgoSpec,
              X: np.ndarray,
              y: np.ndarray,
              splits_inner: list[Split],
              cfg: TuningConfig,
              ) -> tuple[dict[str, Any], float, optuna.Study]:
    """
    Tunes the hyperparameters for spec algorithm on splits_inner
    
    :param spec: specifications for algorithm
    :type spec: AlgoSpec
    :param X: features
    :type X: np.ndarray
    :param y: target
    :type y: np.ndarray
    :param splits_inner: splits used for hyperparameter tuning
    :type splits_inner: list[Split]
    :param cfg: configuration setting for Optuna tuning
    :type cfg: TuningConfig
    :return: (best_params, best_value, study)
    :rtype: tuple[dict[str, Any], float, Study]
    """
    if not spec.tune:
        # no tuning, just evaluate the default model
        base = spec.build({}, cfg.seed)
        est = make_scaled_estimator(base)
        best_value, _ = eval_r2_on_splits(est, X, y, splits_inner, trial=None)
        dummy = optuna.create_study(direction=cfg.direction)
        return {}, best_value, dummy
    
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=cfg.n_startup_trials,
                                         n_warmup_steps=cfg.n_warmup_steps,
                                         )
    
    study = optuna.create_study(direction=cfg.direction,
                                sampler=sampler,
                                pruner=pruner,
                                storage=cfg.storage,
                                study_name=cfg.study_name,
                                load_if_exists=bool(cfg.storage and cfg.study_name))
    
    def objective(trial):
        params = spec.suggest(trial, X.shape[0])
        base = spec.build(params, cfg.seed)
        est = make_scaled_estimator(base)
        mean_r2, _ = eval_r2_on_splits(est, X, y, splits_inner, trial)
        return float(mean_r2)
    
    study.optimize(objective,
                   n_trials=cfg.n_trials,
                   timeout=cfg.timeout,
                   n_jobs=1,
                   show_progress_bar=False)
    
    return study.best_params, study.best_value, study




