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

import pandas as pd

from meta_labels.dataset_io import load_csv_dataset, load_npz_dataset, read_dataset_names
from meta_labels.experiment import CVConfig, ExperimentConfig, run_dataset_experiment
from meta_labels.models import ALGOS
from meta_labels.tune import TuningConfig


def ensure_results_csv(path: Path, algo_names: list[str]) -> None:
    """
    Create results.csv with the correct header if it does not yet exist.
    """
    cols = (
        ["run_id", "dataset"]
        + [f"r2_{a}" for a in algo_names]
        + [f"meta_{a}" for a in algo_names]
        + [f"rank_{a}" for a in algo_names]
        + ["friedman_stat", "friedman_p_value", "critical_distance", "significant", "time_taken_sec"]
    )

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=cols).to_csv(path, index=False)


def already_done(results_csv: Path, dataset_id: str) -> bool:
    """
    True if dataset_id already exists in results.csv.
    """
    if not results_csv.exists():
        return False
    try:
        df = pd.read_csv(results_csv)
        return dataset_id in set(df["dataset"].astype(str).tolist())
    except Exception:
        return False


def validate_algos(algo_names: list[str]) -> None:
    unknown = [a for a in algo_names if a not in ALGOS]
    if unknown:
        raise ValueError(f"Unknown algorithms requested: {unknown}. Available: {list(ALGOS.keys())}")
    if len(algo_names) < 3:
        raise ValueError(
            "At least 3 algorithms are required for Friedman-based multi-label generation. "
            f"Got {len(algo_names)}: {algo_names}"
        )


def save_params(params_log: dict, out_path: Path) -> None:
    """
    Save tuned parameters as rows=model, columns=param names.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(params_log).T.reset_index().rename(columns={"index": "model"})
    df.to_csv(out_path, index=False)


def save_rank_summary(avg_ranks: dict[str, float], out_path: Path) -> None:
    """
    Save average rank summary for one dataset.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = (
        pd.DataFrame(
            [{"algorithm": algo, "avg_rank": rank} for algo, rank in avg_ranks.items()]
        )
        .sort_values("avg_rank", ascending=True)
        .reset_index(drop=True)
    )
    df.to_csv(out_path, index=False)


def save_stats_json(result, out_path: Path) -> None:
    """
    Save per-dataset statistical summary as JSON.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "avg_r2": result.avg_r2,
        "meta_labels": result.meta_labels,
        "avg_ranks": result.avg_ranks,
        "friedman_stat": result.friedman_stat,
        "friedman_p_value": result.friedman_p_value,
        "critical_distance": result.critical_distance,
        "significant": result.significant,
    }
    out_path.write_text(json.dumps(payload, indent=2))


def save_run_manifest(results_dir: Path, args, cfg) -> Path:
    """
    Save a JSON manifest for reproducibility.
    """
    logs_dir = results_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = logs_dir / f"run_{run_id}_config.json"

    manifest = {
        "run_id": run_id,
        "timestamp_local": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable] + sys.argv),
        "cwd": os.getcwd(),
        "args": vars(args),
        "experiment_config": asdict(cfg),
    }

    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Batch generate regression meta-labels:\n"
            "1) mean outer-CV R^2 for each candidate algorithm\n"
            "2) statistical binary multi-labels from Friedman + Nemenyi CD"
        )
    )

    # Inputs
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing dataset files.")
    parser.add_argument("--list-file", type=str, default="dataset_names.txt", help="Text file listing dataset filenames.")
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional explicit dataset filenames to run.")
    parser.add_argument("--npz", action="store_true", help="If set, load .npz datasets with keys X and y instead of CSV.")

    # Outputs
    parser.add_argument("--results-dir", type=str, default="results", help="Directory to save all outputs.")
    parser.add_argument("--results-csv", type=str, default="results.csv", help="Summary CSV filename inside results-dir.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip datasets already present in results.csv.")

    # Algorithms
    parser.add_argument(
        "--algos",
        nargs="*",
        default=["knn", "lr", "lasso", "ridge", "elasticnet"],
        help="Algorithms to run (must exist in registry).",
    )

    # Outer CV
    parser.add_argument("--outer-k", type=int, default=10, help="Outer CV folds.")
    parser.add_argument("--outer-repeats", type=int, default=10, help="Outer CV repeats.")

    # Inner CV for tuning
    parser.add_argument("--inner-k", type=int, default=10, help="Inner CV folds used for tuning.")
    parser.add_argument("--inner-repeats", type=int, default=1, help="Inner CV repeats used for tuning.")

    # Tuning
    parser.add_argument("--n-trials", type=int, default=100, help="Optuna trials per tunable algorithm.")
    parser.add_argument("--timeout", type=int, default=600, help="Optuna timeout per study, in seconds.")
    parser.add_argument("--seed", type=int, default=11, help="Global random seed.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level for Friedman/Nemenyi multi-labels.")

    begin = time.time()
    args = parser.parse_args()

    validate_algos(args.algos)

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)

    perf_dir = results_dir / "perf_mats"
    params_dir = results_dir / "params"
    ranks_dir = results_dir / "ranks"
    stats_dir = results_dir / "stats"
    logs_dir = results_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    results_csv = results_dir / args.results_csv
    ensure_results_csv(results_csv, args.algos)

    if args.datasets and len(args.datasets) > 0:
        dataset_files = args.datasets
    else:
        dataset_files = read_dataset_names(args.list_file)

    cfg = ExperimentConfig(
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

    manifest_path = save_run_manifest(results_dir, args, cfg)
    run_id = manifest_path.stem.replace("run_", "").replace("_config", "")
    print(f"Saved run manifest: {manifest_path}")

    for fname in dataset_files:
        dataset_path = data_dir / fname
        dataset_id = dataset_path.stem

        if args.skip_existing and already_done(results_csv, dataset_id):
            print(f"Skipping (already in results.csv): {dataset_id}")
            continue

        if not dataset_path.exists():
            print(f"Missing dataset: {dataset_path}, skipping.")
            continue

        print(f"\n=== Running: {dataset_id} ===")
        start = time.time()

        try:
            if args.npz:
                X, y, _, _ = load_npz_dataset(dataset_path)
            else:
                X, y, _, _ = load_csv_dataset(dataset_path)

            result = run_dataset_experiment(X, y, cfg)

        except Exception:
            err_path = logs_dir / f"{dataset_id}_error.txt"
            err_path.write_text(traceback.format_exc())
            print(f"[ERROR] {dataset_id}. Full traceback saved to {err_path}")
            continue

        elapsed_time = time.time() - start

        # Save fold-level performance matrix
        perf_path = perf_dir / f"{dataset_id}_perf.csv"
        perf_path.parent.mkdir(parents=True, exist_ok=True)
        result.perf_df.to_csv(perf_path, index=False)

        # Save best parameters
        params_path = params_dir / f"{dataset_id}_params.csv"
        save_params(result.params_log, params_path)

        # Save average ranks
        rank_path = ranks_dir / f"{dataset_id}_ranks.csv"
        save_rank_summary(result.avg_ranks, rank_path)

        # Save stats JSON
        stats_path = stats_dir / f"{dataset_id}_stats.json"
        save_stats_json(result, stats_path)

        # Append summary row
        row = {
            "run_id": run_id,
            "dataset": dataset_id,
            **{f"r2_{a}": round(float(result.avg_r2[a]), 6) for a in args.algos},
            **{f"meta_{a}": int(result.meta_labels[a]) for a in args.algos},
            **{f"rank_{a}": round(float(result.avg_ranks[a]), 6) for a in args.algos},
            "friedman_stat": round(float(result.friedman_stat), 6),
            "friedman_p_value": round(float(result.friedman_p_value), 6),
            "critical_distance": (
                None if result.critical_distance is None else round(float(result.critical_distance), 6)
            ),
            "significant": bool(result.significant),
            "time_taken_sec": round(elapsed_time, 6),
        }

        pd.DataFrame([row]).to_csv(results_csv, mode="a", header=False, index=False)
        print(f"Done: {dataset_id} | time: {elapsed_time:.2f}s")

    total = time.time() - begin
    print(f"\nAll done!\nTime taken: {round(total // 60)}min {round(total % 60)}s")


if __name__ == "__main__":
    main()