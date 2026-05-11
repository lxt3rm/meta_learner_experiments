from __future__ import annotations
from typing import Iterator
import numpy as np

Split = tuple[np.ndarray, np.ndarray]  # (train_idx, test_idx)

def tscv_split(y: np.ndarray, n_splits: int, random_state: int | None = None) -> Iterator[Split]:
    """
    Stratified-like k-fold for regression by sorting y and distribution indices
    across folds with random tie-breaking among smallest folds
    Totally Stratified Cross Validation (TSCV)

    Args:
        y: np.ndarray
            regression target values (n_instances, )
        n_splits: int 
            number of folds
        random_state: int | None
            seed for reproducibility
    
    Yields:
        (train_idx, test_idx): tuple[np.ndarray, np.ndarray]
            Index arrays for each fold
    """
    y = np.asarray(y)
    n_instaces = y.shape[0]

    rng = np.random.default_rng(seed=random_state)

    indices = np.arange(n_instaces)
    sorted_indices = indices[np.argsort(y)]

    folds = [[] for _ in range(n_splits)] 
    fold_lengths = np.zeros(n_splits, dtype=int)

    for idx in sorted_indices:
        min_size = fold_lengths.min()
        candidates = np.flatnonzero(fold_lengths == min_size)
        chosen = int(rng.choice(candidates))
        folds[chosen].append(int(idx))
        fold_lengths[chosen] += 1

    test_mask = np.zeros(n_instaces, dtype=bool)

    for fold in folds:
        test_mask.fill(False)
        test_mask[fold] = True

        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]

        yield train_idx, test_idx

def make_repeated_splits(y: np.ndarray, 
                         k: int = 10,
                         repeats: int = 10, 
                         seed: int = 11) -> list[Split]:
    """
    Precomputes and return all splits for a repeats x k-fold TSCV

    Args:
        y: np.ndarray
            Target values
        k: int
            Number of Folds
        repeats: int
            Number of Repeats
        seed: int
            Seed for reproducibility
    
    Returns:
        returns a list of (train_idx, test_idx)
        total repeats x k splits
    """
    y = np.asarray(y).reshape(-1)
    all_splits = []

    for r in range(repeats):
        curr_seed = seed + r
        all_splits.extend(list(tscv_split(y, n_splits=k, random_state=curr_seed)))
    
    return all_splits