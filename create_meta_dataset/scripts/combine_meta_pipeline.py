#!/usr/bin/env python3
"""
Unified pipeline for building regression meta-data.

Supports three modes:
1) labels   -> compute only meta-labels and save to meta_labels.csv
2) features -> compute only meta-features and save to meta_features.csv
3) both     -> compute both, save each separately, and merge into meta_dataset.csv

This script reuses:
- compute_meta_features.py for problexity regression meta-features
- the existing meta_labels package used by run_batch.py for meta-label generation

Notes
-----
- For CSV datasets, the last column is assumed to be y and all earlier columns are X.
- For label generation, at least 3 algorithms are required because the pipeline uses
  Friedman + Nemenyi based multi-label generation.
- The merged meta-dataset is joined on the 'dataset' column.
- If --list-file is omitted, all .csv files directly under --data-dir are used.

Example Usage:
python -m scripts.combine_meta_pipeline \
  --mode both \
  --data-dir data \
  --out-dir results_meta \
  --continue-on-error
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Reuse meta-feature logic from the uploaded script.
from scripts.compute_meta_features import (
    META_NAMES,
    compute_meta_features,
    load_xy_csv,
    resolve_dataset_path,
)

# Reuse the current meta-label stack used in run_batch.py.
from meta_labels.dataset_io import load_csv_dataset, load_npz_dataset
from meta_labels.experiment import CVConfig, ExperimentConfig, run_dataset_experiment
from meta_labels.models import ALGOS
from meta_labels.tune import TuningConfig


# ---------------------------
# Shared helpers
# ---------------------------

def validate_algos(algo_names: List[str]) -> None:
    unknown = [a for a in algo_names if a not in ALGOS]
    if unknown:
        raise ValueError(f"Unknown algorithms requested: {unknown}. Available: {list(ALGOS.keys())}")
    if len(algo_names) < 3:
        raise ValueError(
            "At least 3 algorithms are required for Friedman-based multi-label generation. "
            f"Got {len(algo_names)}: {algo_names}"
        )


def get_dataset_names(data_dir: Path, list_file: Optional[Path], npz: bool = False) -> List[str]:
    """
    Return dataset filenames to process.

    Priority:
    1) If list_file is provided, read dataset names from it.
    2) Otherwise, discover all dataset files in data_dir.

    For discovery mode:
    - uses *.csv when npz=False
    - uses *.npz when npz=True
    """
    if list_file is not None:
        if not list_file.exists():
            raise FileNotFoundError(f"Dataset list file not found: {list_file}")
        with open(list_file, "r", encoding="utf-8") as f:
            dataset_names = [line.strip() for line in f if line.strip()]
    else:
        pattern = "*.npz" if npz else "*.csv"
        dataset_names = sorted(p.name for p in data_dir.glob(pattern))

    if not dataset_names:
        source = str(list_file) if list_file is not None else str(data_dir)
        raise ValueError(f"No datasets found from source: {source}")

    return dataset_names


def save_run_manifest(out_dir: Path, args: argparse.Namespace, cfg: Optional[ExperimentConfig]) -> Path:
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = logs_dir / f"run_{run_id}_config.json"
    manifest = {
        "run_id": run_id,
        "timestamp_local": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable] + sys.argv),
        "cwd": os.getcwd(),
        "args": vars(args),
        "experiment_config": None if cfg is None else asdict(cfg),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest_path


# ---------------------------
# Meta-features
# ---------------------------

def build_meta_features(
    data_dir: Path,
    dataset_names: List[str],
    continue_on_error: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []

    for name in dataset_names:
        try:
            path = resolve_dataset_path(data_dir, name)
            X, y = load_xy_csv(path)
            feats = compute_meta_features(X, y)
            rows.append({"dataset": Path(name).stem, **feats})
            print(f"[FEATURES OK] {name}")
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            errors.append({"dataset": name, "error": msg})
            print(f"[FEATURES ERR] {name} -> {msg}")
            if not continue_on_error:
                raise

    df = pd.DataFrame(rows)
    if not df.empty:
        ordered_cols = ["dataset"] + META_NAMES
        df = df.reindex(columns=[c for c in ordered_cols if c in df.columns])

    return df, pd.DataFrame(errors)


# ---------------------------
# Meta-labels
# ---------------------------

def build_experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        inner=CVConfig(k=args.inner_k, repeats=args.inner_repeats, seed=args.seed),
        outer=CVConfig(k=args.outer_k, repeats=args.outer_repeats, seed=args.seed),
        tuning=TuningConfig(
            n_trials=args.n_trials,
            timeout=args.timeout,
            seed=args.seed,
            n_startup_trials=max(10, args.n_trials // 10),
            n_warmup_steps=max(1, (args.inner_k * args.inner_repeats) // 3),
        ),
        algo_names=tuple(args.algos),
        alpha=args.alpha,
    )


def build_meta_labels(
    data_dir: Path,
    dataset_names: List[str],
    args: argparse.Namespace,
    artifact_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    validate_algos(args.algos)
    cfg = build_experiment_config(args)

    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []

    for name in dataset_names:
        dataset_path = resolve_dataset_path(data_dir, name)
        dataset_id = dataset_path.stem
        start = time.time()
        print(f"[LABELS RUN] {dataset_id}")

        try:
            if args.npz:
                X, y, _, _ = load_npz_dataset(dataset_path)
            else:
                X, y, _, _ = load_csv_dataset(dataset_path)

            result = run_dataset_experiment(X, y, cfg)
            elapsed = time.time() - start

            row = {
                "dataset": dataset_id,
                **{f"meta_{a}": int(result.meta_labels[a]) for a in args.algos},
                **{f"r2_{a}": float(result.avg_r2[a]) for a in args.algos},
                **{f"rank_{a}": float(result.avg_ranks[a]) for a in args.algos},
                "friedman_stat": float(result.friedman_stat),
                "friedman_p_value": float(result.friedman_p_value),
                "critical_distance": None if result.critical_distance is None else float(result.critical_distance),
                "significant": bool(result.significant),
                "time_taken_sec": float(elapsed),
            }
            rows.append(row)

            if artifact_dir is not None:
                artifact_dir.mkdir(parents=True, exist_ok=True)
                result.perf_df.to_csv(artifact_dir / f"{dataset_id}_perf.csv", index=False)
                pd.DataFrame(result.params_log).T.reset_index().rename(columns={"index": "model"}).to_csv(
                    artifact_dir / f"{dataset_id}_params.csv", index=False
                )
                pd.DataFrame(
                    [{"algorithm": algo, "avg_rank": rank} for algo, rank in result.avg_ranks.items()]
                ).sort_values("avg_rank", ascending=True).to_csv(artifact_dir / f"{dataset_id}_ranks.csv", index=False)
                (artifact_dir / f"{dataset_id}_stats.json").write_text(
                    json.dumps(
                        {
                            "avg_r2": result.avg_r2,
                            "meta_labels": result.meta_labels,
                            "avg_ranks": result.avg_ranks,
                            "friedman_stat": result.friedman_stat,
                            "friedman_p_value": result.friedman_p_value,
                            "critical_distance": result.critical_distance,
                            "significant": result.significant,
                        },
                        indent=2,
                    )
                )

            print(f"[LABELS OK] {dataset_id} | {elapsed:.2f}s")

        except Exception:
            tb = traceback.format_exc()
            errors.append({"dataset": dataset_id, "error": tb})
            print(f"[LABELS ERR] {dataset_id}")
            if not args.continue_on_error:
                raise

    return pd.DataFrame(rows), pd.DataFrame(errors)


# ---------------------------
# Main
# ---------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Unified meta-feature / meta-label / meta-dataset builder.")

    parser.add_argument("--mode", choices=["labels", "features", "both"], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing dataset files.")
    parser.add_argument(
        "--list-file",
        type=Path,
        default=None,
        help="Optional text file listing dataset filenames. If omitted, all matching dataset files in --data-dir are used.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results_meta"), help="Directory for outputs.")
    parser.add_argument("--npz", action="store_true", help="Load .npz datasets with keys X and y instead of CSV.")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="If set, log failing datasets and continue instead of raising.",
    )

    # Meta-label options
    parser.add_argument(
        "--algos",
        nargs="*",
        default=["knn", "lr", "lasso", "ridge", "elasticnet"],
        help="Algorithms for meta-label generation.",
    )
    parser.add_argument("--outer-k", type=int, default=10)
    parser.add_argument("--outer-repeats", type=int, default=10)
    parser.add_argument("--inner-k", type=int, default=10)
    parser.add_argument("--inner-repeats", type=int, default=1)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--save-label-artifacts",
        action="store_true",
        help="Also save per-dataset label-generation artifacts (perf/params/ranks/stats).",
    )

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dataset_names = get_dataset_names(args.data_dir, args.list_file, npz=args.npz)
    print(f"Found {len(dataset_names)} datasets.")

    cfg = build_experiment_config(args) if args.mode in {"labels", "both"} else None
    manifest_path = save_run_manifest(args.out_dir, args, cfg)
    print(f"Saved run manifest: {manifest_path}")

    features_df: Optional[pd.DataFrame] = None
    labels_df: Optional[pd.DataFrame] = None

    # 1) Features
    if args.mode in {"features", "both"}:
        features_df, feat_err_df = build_meta_features(
            data_dir=args.data_dir,
            dataset_names=dataset_names,
            continue_on_error=args.continue_on_error,
        )
        features_path = args.out_dir / "meta_features.csv"
        features_df.to_csv(features_path, index=False)
        print(f"Saved meta-features: {features_path}")

        if not feat_err_df.empty:
            feat_err_path = args.out_dir / "logs" / "meta_features.errors.csv"
            feat_err_path.parent.mkdir(parents=True, exist_ok=True)
            feat_err_df.to_csv(feat_err_path, index=False)
            print(f"Saved feature errors: {feat_err_path}")

    # 2) Labels
    if args.mode in {"labels", "both"}:
        artifact_dir = args.out_dir / "label_artifacts" if args.save_label_artifacts else None
        labels_df, label_err_df = build_meta_labels(
            data_dir=args.data_dir,
            dataset_names=dataset_names,
            args=args,
            artifact_dir=artifact_dir,
        )

        labels_full_path = args.out_dir / "meta_labels_full.csv"
        labels_df.to_csv(labels_full_path, index=False)
        print(f"Saved full meta-labels: {labels_full_path}")

        meta_cols = [c for c in labels_df.columns if c.startswith("meta_")]
        r2_cols = [c for c in labels_df.columns if c.startswith("r2_")]
        labels_clean = labels_df[["dataset"] + meta_cols + r2_cols].copy()

        labels_path = args.out_dir / "meta_labels.csv"
        labels_clean.to_csv(labels_path, index=False)
        print(f"Saved clean meta-labels: {labels_path}")

        if not label_err_df.empty:
            label_err_path = args.out_dir / "logs" / "meta_labels.errors.csv"
            label_err_path.parent.mkdir(parents=True, exist_ok=True)
            label_err_df.to_csv(label_err_path, index=False)
            print(f"Saved label errors: {label_err_path}")

    # 3) Merge
    if args.mode == "both":
        if features_df is None or labels_df is None:
            raise RuntimeError("Internal error: expected both features_df and labels_df in mode='both'.")

        meta_cols = [c for c in labels_df.columns if c.startswith("meta_")]
        r2_cols = [c for c in labels_df.columns if c.startswith("r2_")]
        labels_clean = labels_df[["dataset"] + meta_cols + r2_cols].copy()

        meta_dataset = pd.merge(features_df, labels_clean, on="dataset", how="inner")
        meta_dataset_path = args.out_dir / "meta_dataset.csv"
        meta_dataset.to_csv(meta_dataset_path, index=False)
        print(f"Saved combined meta-dataset: {meta_dataset_path}")

        merge_report = {
            "n_features_rows": int(len(features_df)),
            "n_labels_rows": int(len(labels_clean)),
            "n_merged_rows": int(len(meta_dataset)),
            "feature_only_datasets": sorted(set(features_df["dataset"]) - set(labels_clean["dataset"])),
            "label_only_datasets": sorted(set(labels_clean["dataset"]) - set(features_df["dataset"])),
        }
        merge_report_path = args.out_dir / "logs" / "merge_report.json"
        merge_report_path.parent.mkdir(parents=True, exist_ok=True)
        merge_report_path.write_text(json.dumps(merge_report, indent=2))
        print(f"Saved merge report: {merge_report_path}")

    print("Done.")


if __name__ == "__main__":
    main()
