#!/usr/bin/env python3
"""
Run the meta-learner under one augmentation method across a learning-curve
sweep of (train_size, seed), retaining per-seed scores in long format.

The script trains the meta-learner fresh for every (train_size, seed) -- no
cached predictions. It produces one CSV file per method:

    results_5May/{method}_per_seed_scores.csv

with columns: method, metric, train_size, seed, score.

Pairing across methods: the existing pipeline seeds K-fold splits with
``KFold(random_state=seed + r)`` (see eval_meta.py), so identical seed values
across the three method runs produce identical real-row partitions. Paired
t-tests downstream are therefore valid by construction.

Note on ``no_aug``: the synthetic set is unused and ``train_size`` has no
effect on the result. We evaluate once per seed and replicate the score
across every train_size point so the CSV is shape-compatible with the
uniform/margin runs.

Example:
    python3 scripts/run_eval.py --method uniform \\
        --out results_5May/uniform_per_seed_scores.csv
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from eval_meta import (
    evaluate_meta_learner,
    infer_feature_cols,
    infer_target_cols,
    parse_seeds,
)
from eval_meta_multilabel import evaluate_meta_learner_multilabel

METHOD_CHOICES = ["no_aug", "uniform", "margin"]
ALL_SHORT_METRICS = ["r2", "hamming", "subset_acc", "partial_acc"]
SHORT_TO_LONG = {
    "hamming": "hamming_loss",
    "subset_acc": "subset_accuracy",
    "partial_acc": "partial_label_accuracy",
}
ML_SHORT_METRICS = list(SHORT_TO_LONG.keys())


def build_default_train_sizes(n_total: int, step: int = 20) -> List[int]:
    if n_total <= 0:
        raise ValueError("Synthetic meta-dataset is empty; cannot build train sizes.")
    sizes = list(range(step, n_total + 1, step))
    if not sizes or sizes[-1] != n_total:
        sizes.append(n_total)
    return sizes


def derive_setting(method: str, train_size: int, df_synth: pd.DataFrame):
    """Map (method, train_size) onto the (df_synth, margin, nsyn) triplet."""
    if method == "no_aug":
        return None, False, 0
    return df_synth, (method == "margin"), int(train_size)


def evaluate_one(
    method: str,
    train_size: int,
    seed: int,
    *,
    df: pd.DataFrame,
    df_synth: pd.DataFrame,
    feature_cols: List[str],
    r2_targets: List[str],
    ml_targets: List[str],
    n_splits: int,
    n_repeats: int,
    alpha: float,
    want_r2: bool,
    want_ml: bool,
) -> Dict[str, float]:
    df_synth_arg, margin_flag, nsyn_arg = derive_setting(method, train_size, df_synth)
    out: Dict[str, float] = {}

    if want_r2:
        rep_r2, _ = evaluate_meta_learner(
            df=df,
            df_synth=df_synth_arg,
            feature_cols=feature_cols,
            target_cols=r2_targets,
            n_splits=n_splits,
            n_repeats=n_repeats,
            margin=margin_flag,
            nsyn=nsyn_arg,
            alpha=alpha,
            seed=seed,
        )
        # mean across the 5 regression targets per repeat, then mean across repeats
        out["r2"] = float(rep_r2[r2_targets].mean(axis=1).mean())

    if want_ml:
        rep_ml, _, _ = evaluate_meta_learner_multilabel(
            df=df,
            df_synth=df_synth_arg,
            feature_cols=feature_cols,
            target_cols=ml_targets,
            n_splits=n_splits,
            n_repeats=n_repeats,
            margin=margin_flag,
            nsyn=nsyn_arg,
            alpha=alpha,
            seed=seed,
        )
        for short in ML_SHORT_METRICS:
            out[short] = float(rep_ml[SHORT_TO_LONG[short]].mean())

    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-seed evaluation of the meta-learner across a learning-curve sweep, for one augmentation method."
    )
    parser.add_argument("--method", required=True, choices=METHOD_CHOICES)
    parser.add_argument(
        "--meta-dataset",
        type=Path,
        default=Path("results_meta/meta_dataset.csv"),
        help="Path to the real meta-dataset CSV.",
    )
    parser.add_argument(
        "--synthetic-meta-dataset",
        type=Path,
        default=Path("results_meta/syn_meta_dataset.csv"),
        help="Path to the synthetic meta-dataset CSV (used by uniform/margin; loaded but unused for no_aug).",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=ALL_SHORT_METRICS,
        choices=ALL_SHORT_METRICS,
        help="Metrics to compute (subset of r2/hamming/subset_acc/partial_acc).",
    )
    parser.add_argument(
        "--train-sizes",
        nargs="+",
        type=int,
        default=None,
        help="Train sizes to evaluate. Default: [20, 40, ..., N] where N = len(synthetic dataset); endpoint appended if not divisible by 20.",
    )
    parser.add_argument("--seed", type=int, default=11, help="Base random seed.")
    parser.add_argument("--n-seeds", type=int, default=10, help="Number of seeds when --seeds is not provided.")
    parser.add_argument("--seed-step", type=int, default=1, help="Step between sweep seeds.")
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help='Comma-separated seeds, e.g. "11,12,13,14". Overrides --seed/--n-seeds/--seed-step.',
    )
    parser.add_argument("--n-splits", type=int, default=10, help="K-fold splits.")
    parser.add_argument("--n-repeats", type=int, default=10, help="Repeated K-fold repeats.")
    parser.add_argument("--alpha", type=float, default=10.0, help="Margin softmax temperature.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path. Default: results_5May/{method}_per_seed_scores.csv.",
    )

    args = parser.parse_args()

    # Load the real and synthetic datasets once.
    df = pd.read_csv(args.meta_dataset)
    df_synth = pd.read_csv(args.synthetic_meta_dataset)

    if "dataset" not in df.columns:
        raise ValueError("meta_dataset.csv must contain a 'dataset' column.")

    r2_targets = infer_target_cols(df, target_prefix="r2_")
    ml_targets = infer_target_cols(df, target_prefix="meta_")
    feature_cols = infer_feature_cols(df, target_cols=r2_targets + ml_targets)

    # Sanity: synthetic dataset must contain the same features and targets.
    missing = [c for c in feature_cols + r2_targets + ml_targets if c not in df_synth.columns]
    if missing:
        raise ValueError(f"Synthetic dataset is missing required columns: {missing}")

    # Resolve train sizes.
    if args.train_sizes:
        train_sizes = sorted(set(int(t) for t in args.train_sizes))
    else:
        train_sizes = build_default_train_sizes(len(df_synth))

    seeds = parse_seeds(args)

    want_r2 = "r2" in args.metrics
    want_ml = any(m in args.metrics for m in ML_SHORT_METRICS)

    out_path = args.out or Path(f"results_5May/{args.method}_per_seed_scores.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== run_eval.py ({args.method}) ===")
    print(f"Real rows:      {len(df)}")
    print(f"Synthetic rows: {len(df_synth)}")
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"R² targets ({len(r2_targets)}): {r2_targets}")
    print(f"ML targets ({len(ml_targets)}): {ml_targets}")
    print(f"Train sizes ({len(train_sizes)}): {train_sizes}")
    print(f"Seeds ({len(seeds)}): {seeds}")
    print(f"Metrics: {args.metrics}")
    print(f"K-fold: {args.n_splits} splits × {args.n_repeats} repeats")
    print(f"Output: {out_path}")
    print()

    rows: List[Dict[str, object]] = []
    failures: List[str] = []

    common_kwargs = dict(
        df=df,
        df_synth=df_synth,
        feature_cols=feature_cols,
        r2_targets=r2_targets,
        ml_targets=ml_targets,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        alpha=args.alpha,
        want_r2=want_r2,
        want_ml=want_ml,
    )

    if args.method == "no_aug":
        # train_size has no effect; compute once per seed and replicate.
        per_seed_score: Dict[int, Dict[str, float]] = {}
        for seed in seeds:
            print(f"[no_aug] seed={seed} (single eval, replicated across {len(train_sizes)} train sizes) ...", flush=True)
            try:
                per_seed_score[seed] = evaluate_one(
                    method="no_aug",
                    train_size=train_sizes[0],
                    seed=seed,
                    **common_kwargs,
                )
                print(f"  -> {per_seed_score[seed]}")
            except Exception as exc:  # noqa: BLE001
                msg = f"[FAIL] no_aug seed={seed}: {exc!r}"
                print(msg, file=sys.stderr)
                traceback.print_exc()
                failures.append(msg)
                continue

        for ts in train_sizes:
            for seed, scores in per_seed_score.items():
                for short in args.metrics:
                    if short not in scores:
                        continue
                    rows.append(
                        {
                            "method": "no_aug",
                            "metric": short,
                            "train_size": int(ts),
                            "seed": int(seed),
                            "score": scores[short],
                        }
                    )
    else:
        for ts in train_sizes:
            for seed in seeds:
                print(f"[{args.method}] train_size={ts} seed={seed} ...", flush=True)
                try:
                    scores = evaluate_one(
                        method=args.method,
                        train_size=ts,
                        seed=seed,
                        **common_kwargs,
                    )
                    print(f"  -> {scores}")
                except Exception as exc:  # noqa: BLE001
                    msg = f"[FAIL] {args.method} train_size={ts} seed={seed}: {exc!r}"
                    print(msg, file=sys.stderr)
                    traceback.print_exc()
                    failures.append(msg)
                    continue

                for short in args.metrics:
                    if short not in scores:
                        continue
                    rows.append(
                        {
                            "method": args.method,
                            "metric": short,
                            "train_size": int(ts),
                            "seed": int(seed),
                            "score": scores[short],
                        }
                    )

    df_out = pd.DataFrame(rows, columns=["method", "metric", "train_size", "seed", "score"])
    df_out.to_csv(out_path, index=False)

    print()
    print(f"Wrote {len(df_out)} rows to {out_path}")
    if df_out.empty:
        print("(no rows; all evaluations failed)")
    else:
        coverage = (
            df_out.groupby("metric")
            .agg(n_seeds=("seed", "nunique"), n_train_sizes=("train_size", "nunique"), n_rows=("score", "count"))
            .reset_index()
        )
        print("\nCoverage summary:")
        print(coverage.to_string(index=False))

    if failures:
        print(f"\n{len(failures)} failure(s):")
        for f in failures:
            print(f"  {f}")


if __name__ == "__main__":
    main()
