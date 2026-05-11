#!/usr/bin/env python3
"""
Compute problexity regression meta-features for a list of datasets.

- Input: dataset_names.txt (one dataset per line)
- Data: CSV files where the LAST column is y, all others are X
- Output: meta_features.csv (created or updated)

Usage:
  python compute_meta_features.py \
    --data-dir ../continuous_data \
    --list-file dataset_names.txt \
    --out meta_features.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from problexity.regression import c1, c2, c3, c4, l1, l2, l3, s1, s2, s3, s4, t2


META_FUNCS: List[Callable] = [c1, c2, c3, c4, l1, l2, l3, s1, s2, s3, s4, t2]
META_NAMES: List[str] = [fn.__name__.upper() for fn in META_FUNCS]


def read_dataset_list(list_file: Path) -> List[str]:
    lines = list_file.read_text().splitlines()
    names = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        names.append(s)
    return names


def resolve_dataset_path(data_dir: Path, dataset_name: str) -> Path:
    """
    Tries:
      1) data_dir / dataset_name (as-is)
      2) data_dir / (dataset_name + ".csv") if no suffix
    """
    p = data_dir / dataset_name
    if p.exists():
        return p
    if p.suffix == "":
        p2 = p.with_suffix(".csv")
        if p2.exists():
            return p2
    raise FileNotFoundError(f"Could not find dataset file for '{dataset_name}' under '{data_dir}'")


def load_xy_csv(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assumes last column is y. Forces X to float (prevents problexity dtype casting issues).
    """
    df = pd.read_csv(path)

    if df.shape[1] < 2:
        raise ValueError(f"Dataset must have at least 2 columns (X + y). Got {df.shape[1]} in {path}")

    # Convert all to numeric if possible (will make non-numeric -> NaN)
    df = df.apply(pd.to_numeric, errors="coerce")

    # Drop rows with missing values (simple, robust default)
    df = df.dropna(axis=0, how="any")
    if df.empty:
        raise ValueError(f"After dropping NaNs, dataset is empty: {path}")

    X = df.iloc[:, :-1].to_numpy(dtype=float, copy=True)  # important: float
    y = df.iloc[:, -1].to_numpy(copy=True)

    # Ensure y is 1D float
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X rows != y length for {path}: {X.shape[0]} vs {y.shape[0]}")

    return X, y


def compute_meta_features(X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """
    Computes all problexity measures in META_FUNCS.
    """
    out: Dict[str, float] = {}
    for fn, name in zip(META_FUNCS, META_NAMES):
        val = fn(X, y)
        # Make sure it's JSON/CSV-friendly scalar
        if isinstance(val, (np.generic,)):
            val = val.item()
        out[name] = max(float(val), 0)
    return out


def upsert_meta_features_csv(out_csv: Path, rows: List[Dict[str, object]]) -> None:
    """
    Upsert by 'dataset' key:
      - If meta_features.csv exists: update matching dataset rows, append new ones
      - If not: create new file

    Preserves any extra columns already present in the CSV.
    """
    new_df = pd.DataFrame(rows)

    if out_csv.exists():
        old_df = pd.read_csv(out_csv)
        if "dataset" not in old_df.columns:
            raise ValueError(f"Existing {out_csv} has no 'dataset' column; cannot upsert safely.")

        # Merge with preference to new values for feature columns
        merged = old_df.set_index("dataset")
        incoming = new_df.set_index("dataset")

        # Ensure all incoming columns exist
        for col in incoming.columns:
            if col not in merged.columns:
                merged[col] = np.nan

        # Update overlapping datasets for incoming columns
        merged.update(incoming)

        # Append brand-new datasets
        missing = incoming.index.difference(merged.index)
        if len(missing) > 0:
            merged = pd.concat([merged, incoming.loc[missing]], axis=0)

        merged = merged.reset_index()

        # Optional: keep consistent column order (dataset first, then known meta features, then extras)
        extras = [c for c in merged.columns if c not in (["dataset"] + META_NAMES)]
        ordered_cols = ["dataset"] + META_NAMES + extras
        merged = merged.reindex(columns=[c for c in ordered_cols if c in merged.columns])

        merged.to_csv(out_csv, index=False)
    else:
        # Create with nice column order
        cols = ["dataset"] + META_NAMES
        new_df = new_df.reindex(columns=cols)
        new_df.to_csv(out_csv, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing dataset CSVs")
    ap.add_argument("--list-file", type=Path, default=Path("dataset_names.txt"), help="dataset_names.txt path")
    ap.add_argument("--out", type=Path, default=Path("meta_features.csv"), help="Output CSV path")
    ap.add_argument(
        "--continue-on-error",
        action="store_true",
        help="If set, logs errors and continues; otherwise raises on first failure.",
    )
    args = ap.parse_args()

    data_dir: Path = args.data_dir
    list_file: Path = args.list_file
    out_csv: Path = args.out

    dataset_names = read_dataset_list(list_file)
    if not dataset_names:
        raise ValueError(f"No dataset names found in {list_file}")

    rows: List[Dict[str, object]] = []
    errors: List[Tuple[str, str]] = []

    for name in dataset_names:
        try:
            path = resolve_dataset_path(data_dir, name)
            X, y = load_xy_csv(path)
            feats = compute_meta_features(X, y)
            row: Dict[str, object] = {"dataset": name, **feats}
            rows.append(row)
            print(f"[OK] {name}")
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            errors.append((name, msg))
            print(f"[ERR] {name} -> {msg}")
            if not args.continue_on_error:
                raise

    if rows:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        upsert_meta_features_csv(out_csv, rows)
        print(f"\nWrote/updated: {out_csv}")

    if errors:
        # Write a small error log next to output CSV
        err_path = out_csv.with_suffix(".errors.csv")
        pd.DataFrame(errors, columns=["dataset", "error"]).to_csv(err_path, index=False)
        print(f"Some datasets failed. Error log: {err_path}")


if __name__ == "__main__":
    main()