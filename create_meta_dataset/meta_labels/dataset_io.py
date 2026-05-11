from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def load_npz_dataset(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """
    Load a regression dataset from a .npz file containing arrays X and y.

    Expected keys:
      - 'X': shape (n_samples, n_features)
      - 'y': shape (n_samples,) or (n_samples, 1)

    Returns:
      X, y, feature_names, target_name
    """
    path = Path(path)
    data = np.load(path, allow_pickle=False)

    if "X" not in data or "y" not in data:
        raise ValueError(f"{path.name}: .npz must contain keys 'X' and 'y'. Found keys: {list(data.keys())}")

    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64).reshape(-1)

    if X.ndim != 2:
        raise ValueError(f"{path.name}: X must be 2D, got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"{path.name}: y must be 1D after reshape, got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"{path.name}: X/y row mismatch: {X.shape[0]} vs {y.shape[0]}")
    if X.shape[0] < 5:
        raise ValueError(f"{path.name}: too few samples: {X.shape[0]}")

    feature_names = [f"x{i}" for i in range(X.shape[1])]
    target_name = "y"
    return X, y, feature_names, target_name

def load_csv_dataset(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """
    Load a regression dataset from CSV
    
    Assumptions:
        All columns are numeric
        Last column is the target y

    Args:
        path: path of dataset CSV in either string of a Path e.g. "data/Airfoil.csv"

    Returns:
        returns a tuple of (X, y, feature_names, target_name)

        X: (n_instances, n_features) float64
        y: (n_instances, ) float64
        feature_names: list of column names
        target_name: target column name
    """
    path = Path(path)
    df = pd.read_csv(path)

    feature_names = df.columns[:-1].tolist()
    target_name = str(df.columns[-1])

    X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = df.iloc[:, -1].to_numpy(dtype=np.float64).reshape(-1)

    return X, y, feature_names, target_name

def read_dataset_names(list_file: str | Path) -> list[str]:
    """
    Read a text file containing filenames (one per line).
    Ignores blank lines and comments starting with #

    e.g.
    dataset_names.txt
    Airfoil.csv
    CPU.csv

    Args:
        list_file: path of text file

    Returns:
        returns a list of dataset filenames
    """
    list_file = Path(list_file)
    items = []

    for line in list_file.read_text().splitlines():
        line = line.strip()

        if not line or line.startswith("#"):
            continue
        items.append(line)
    
    return items

