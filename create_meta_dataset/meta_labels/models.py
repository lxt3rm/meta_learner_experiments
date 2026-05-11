from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable

import optuna
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.neighbors import KNeighborsRegressor


@dataclass(frozen=True)
class AlgoSpec:
    """
    Registry entry for one candidate algorithm.

    Attributes
    ----------
    name:
        Algorithm name.
    tune:
        Whether hyperparameter tuning is needed.
    suggest:
        Function: suggest(trial, n_instances) -> params_dict
    build:
        Function: build(params, seed) -> sklearn estimator
    """
    name: str
    tune: bool
    suggest: Callable[[optuna.Trial, int], dict[str, Any]]
    build: Callable[[dict[str, Any], int], Any]


# -------------------------
# Linear Regression
# -------------------------
def _suggest_none(trial: optuna.Trial, n_instances: int) -> dict[str, Any]:
    return {}


def _build_lr(params: dict[str, Any], seed: int) -> Any:
    return LinearRegression()


# -------------------------
# Ridge / Lasso
# -------------------------
def _suggest_alpha(trial: optuna.Trial, n_instances: int) -> dict[str, Any]:
    return {"alpha": trial.suggest_float("alpha", 1e-5, 1e1, log=True)}


def _build_ridge(params: dict[str, Any], seed: int) -> Any:
    return Ridge(alpha=params["alpha"], random_state=seed)


def _build_lasso(params: dict[str, Any], seed: int) -> Any:
    return Lasso(
        alpha=params["alpha"],
        random_state=seed,
        max_iter=10000,
    )


# -------------------------
# Elastic Net
# -------------------------
def _suggest_elasticnet(trial: optuna.Trial, n_instances: int) -> dict[str, Any]:
    return {
        "alpha": trial.suggest_float("alpha", 1e-5, 1e1, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 1e-3, 1.0 - 1e-3),
    }


def _build_elasticnet(params: dict[str, Any], seed: int) -> Any:
    return ElasticNet(
        alpha=params["alpha"],
        l1_ratio=params["l1_ratio"],
        random_state=seed,
        max_iter=10000,
    )


# -------------------------
# KNN
# -------------------------
def _suggest_knn(trial: optuna.Trial, n_instances: int) -> dict[str, Any]:
    max_k = max(1, n_instances // 3)
    return {
        "n_neighbors": trial.suggest_int("n_neighbors", 1, max_k),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
    }


def _build_knn(params: dict[str, Any], seed: int) -> Any:
    return KNeighborsRegressor(
        n_neighbors=params["n_neighbors"],
        weights=params["weights"],
    )


ALGOS: dict[str, AlgoSpec] = {
    "knn": AlgoSpec("knn", True, _suggest_knn, _build_knn),
    "lr": AlgoSpec("lr", False, _suggest_none, _build_lr),
    "lasso": AlgoSpec("lasso", True, _suggest_alpha, _build_lasso),
    "ridge": AlgoSpec("ridge", True, _suggest_alpha, _build_ridge),
    "elasticnet": AlgoSpec("elasticnet", True, _suggest_elasticnet, _build_elasticnet),
}