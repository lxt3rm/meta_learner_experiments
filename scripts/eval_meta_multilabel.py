#!/usr/bin/env python3
"""
Evaluate the multi-label view of the meta-learning task using the existing
meta_* label columns and the same repeated K-fold / augmentation protocol as
the regression pipeline.

Example usage:
python3 scripts/eval_meta_multilabel.py \
  --meta-dataset results_meta/meta_dataset.csv \
  --seed-sweep \
  --save \
  --outdir outputs_multilabel/no_aug

python3 scripts/eval_meta_multilabel.py \
  --meta-dataset results_meta/meta_dataset.csv \
  --synthetic-meta-dataset results_meta/syn_meta_dataset.csv \
  --seed-sweep \
  --nsyn 241 \
  --save \
  --outdir outputs_multilabel/uniform_aug

python3 scripts/eval_meta_multilabel.py \
  --meta-dataset results_meta/meta_dataset.csv \
  --synthetic-meta-dataset results_meta/syn_meta_dataset.csv \
  --seed-sweep \
  --margin \
  --nsyn 241 \
  --save \
  --outdir outputs_multilabel/margin_aug
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, hamming_loss
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eval_meta import (
    load_meta_datasets,
    parse_seeds,
    perp_dist_to_prob,
    precompute_perp_dist,
)

PRIMARY_METRIC = "hamming_loss"
METRIC_ORDER = ["hamming_loss", "subset_accuracy", "partial_label_accuracy"]
LOWER_IS_BETTER_METRICS = {"hamming_loss"}


def partial_label_accuracy(y_true, y_pred) -> float:
    """Per-element accuracy averaged across both labels and instances.

    For a K-label binary problem, awards 1/K credit per correct entry in the
    label vector. Equivalent to ``1 - hamming_loss`` for binary multi-label
    inputs, but reported alongside it for paper readability.

    >>> import numpy as np
    >>> y = np.array([[1, 0, 1, 0, 1]])
    >>> partial_label_accuracy(y, y) == 1.0
    True
    >>> partial_label_accuracy(y, np.array([[1, 0, 0, 0, 1]])) == 0.8
    True
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")
    return float((y_true == y_pred).mean())


def make_meta_classifier():
    """
    Return the active multi-label learner as Binary Relevance with one
    GaussianNB classifier per label.

    GaussianNB is used with sklearn defaults because the meta-features are
    continuous dense values (C*, L*, S*, T*), making it the most appropriate
    default Naive Bayes variant in this repository.
    """
    return Pipeline(
        [
            ("x_scaler", StandardScaler()),
            ("binary_relevance", MultiOutputClassifier(GaussianNB())),
        ]
    )


def safe_std(values: pd.Series) -> float:
    if len(values) <= 1:
        return 0.0
    return float(values.std(ddof=1))


def metric_direction(metric_name: str) -> str:
    return "lower_is_better" if metric_name in LOWER_IS_BETTER_METRICS else "higher_is_better"


def finalize_metric_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    summary_df = summary_df.copy()
    summary_df["is_primary"] = summary_df["metric"].eq(PRIMARY_METRIC)
    summary_df["optimization_direction"] = summary_df["metric"].map(metric_direction)
    summary_df["metric_rank"] = summary_df["metric"].map({metric: idx for idx, metric in enumerate(METRIC_ORDER)})
    summary_df = summary_df.sort_values(["metric_rank", "metric"], kind="stable").drop(columns=["metric_rank"])
    return summary_df.reset_index(drop=True)


def fit_predict_multilabel_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, int]:
    model = make_meta_classifier()
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test).astype(int)

    binary_relevance = model.named_steps["binary_relevance"]
    n_estimators = len(binary_relevance.estimators_)
    if n_estimators != y_train.shape[1]:
        raise RuntimeError(
            f"Expected one binary classifier per label, but fitted {n_estimators} "
            f"classifiers for {y_train.shape[1]} labels."
        )

    return y_pred, n_estimators


def compute_repeat_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    return {
        "hamming_loss": hamming_loss(y_true, y_pred),
        "subset_accuracy": accuracy_score(y_true, y_pred),
        "partial_label_accuracy": partial_label_accuracy(y_true, y_pred),
    }


def evaluate_meta_learner_multilabel(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
    n_splits: int,
    n_repeats: int,
    margin: bool,
    nsyn: int,
    seed: int = 11,
    df_synth: Optional[pd.DataFrame] = None,
    alpha: float = 10.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    Repeated K-fold OOF evaluation on REAL rows.
    If df_synth is provided, it is appended to the TRAIN set in every fold.
    """
    rng = np.random.default_rng(seed=seed)
    x_real = df[feature_cols].to_numpy()
    y_real = df[target_cols].to_numpy(dtype=int)

    if df_synth is not None:
        x_synth = df_synth[feature_cols].to_numpy()
        y_synth = df_synth[target_cols].to_numpy(dtype=int)

        if margin:
            required_margin_cols = {"r2_knn", "r2_lr"}
            missing_margin_cols = [c for c in required_margin_cols if c not in df_synth.columns]
            if missing_margin_cols:
                raise ValueError(
                    "Margin-based augmentation requires the synthetic meta-dataset to "
                    f"contain {sorted(required_margin_cols)}. Missing: {missing_margin_cols}"
                )
            y_synth_by_target = {col: df_synth[col].to_numpy() for col in ["r2_knn", "r2_lr"]}
            perp_dist = precompute_perp_dist(y_synth_by_target)
            prob = perp_dist_to_prob(perp_dist, alpha=alpha)
        else:
            prob = None
    else:
        x_synth = None
        y_synth = None
        prob = None

    repeat_records: List[Dict[str, float]] = []
    n_binary_classifiers = len(target_cols)

    for r in range(n_repeats):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        y_oof = np.full(shape=(len(df), len(target_cols)), fill_value=-1, dtype=int)

        for train_idx, test_idx in kf.split(x_real):
            x_train_real, x_test_real = x_real[train_idx], x_real[test_idx]
            y_train_real = y_real[train_idx]

            chosen_instances = None
            if x_synth is not None:
                n_instances = x_synth.shape[0]
                indices = np.arange(n_instances)
                replace_flag = nsyn > n_instances

                if margin:
                    if prob is None:
                        raise RuntimeError("Internal error: prob is None while margin=True.")
                    chosen_instances = rng.choice(indices, size=nsyn, replace=replace_flag, p=prob)
                else:
                    chosen_instances = rng.choice(indices, size=nsyn, replace=replace_flag)

                x_train = np.vstack([x_train_real, x_synth[chosen_instances]])
            else:
                x_train = x_train_real

            y_train = y_train_real
            if y_synth is not None:
                if chosen_instances is None:
                    raise RuntimeError(
                        "Internal error: chosen_instances is None but synthetic labels exist."
                    )
                y_train = np.vstack([y_train, y_synth[chosen_instances]])

            y_pred_matrix, fitted_estimators = fit_predict_multilabel_classifier(
                x_train=x_train,
                y_train=y_train,
                x_test=x_test_real,
            )
            n_binary_classifiers = fitted_estimators
            y_oof[test_idx] = y_pred_matrix

        if (y_oof < 0).any():
            raise RuntimeError(f"Missing OOF predictions in repeat {r + 1}")

        overall_metrics = compute_repeat_metrics(y_real, y_oof)
        overall_metrics["repeat"] = r + 1
        repeat_records.append(overall_metrics)

    repeat_scores_df = pd.DataFrame(repeat_records)

    summary_df = pd.DataFrame(
        [
            {"metric": col, "mean": repeat_scores_df[col].mean(), "std": safe_std(repeat_scores_df[col])}
            for col in METRIC_ORDER
        ]
    )
    summary_df = finalize_metric_summary(summary_df)

    return repeat_scores_df, summary_df, n_binary_classifiers


def save_json(path: Path, payload: Dict) -> None:
    path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-label meta-learner evaluation with repeated K-fold OOF metrics"
    )
    parser.add_argument(
        "--meta-dataset",
        type=Path,
        default=Path("results_meta/meta_dataset.csv"),
        help="Path to real meta_dataset.csv",
    )
    parser.add_argument(
        "--synthetic-meta-dataset",
        type=Path,
        default=None,
        help="Optional path to synthetic meta_dataset.csv (appended to TRAIN folds only)",
    )
    parser.add_argument("--margin", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--nsyn", type=int, default=10, help="num of synthetic instances sampled per fold")
    parser.add_argument("--alpha", type=float, default=10.0, help="temperature for margin softmax: p ∝ exp(-alpha * dist)")
    parser.add_argument("--n-splits", type=int, default=10, help="Number of folds for K-fold CV")
    parser.add_argument("--n-repeats", type=int, default=10, help="Number of repeats for repeated K-fold CV")
    parser.add_argument("--seed", type=int, default=11, help="Base random seed")
    parser.add_argument("--outdir", type=Path, default=Path("outputs_multilabel"), help="Directory for evaluation outputs")

    parser.add_argument("--seed-sweep", action="store_true", help="Run evaluation over a sweep of seeds")
    parser.add_argument("--n-seeds", type=int, default=10, help="Number of seeds in sweep (if --seeds not provided)")
    parser.add_argument("--seed-step", type=int, default=1, help="Step size for sweep seeds")
    parser.add_argument("--seeds", type=str, default=None, help='Comma-separated explicit seeds, e.g. "11,21,31"')

    args = parser.parse_args()

    df, df_synth, feature_cols, target_cols = load_meta_datasets(
        meta_dataset=args.meta_dataset,
        synthetic_meta_dataset=args.synthetic_meta_dataset,
        target_prefix="meta_",
    )

    if args.n_splits > len(df):
        raise ValueError(f"n_splits={args.n_splits} cannot exceed number of rows={len(df)}")

    if not args.seed_sweep:
        repeat_scores_df, summary_df, n_binary_classifiers = evaluate_meta_learner_multilabel(
            df=df,
            df_synth=df_synth,
            margin=args.margin,
            nsyn=args.nsyn,
            alpha=args.alpha,
            feature_cols=feature_cols,
            target_cols=target_cols,
            n_splits=args.n_splits,
            n_repeats=args.n_repeats,
            seed=args.seed,
        )
        repeat_scores_df.insert(0, "seed", args.seed)

        if args.save:
            args.outdir.mkdir(parents=True, exist_ok=True)
            repeat_path = args.outdir / "meta_multilabel_repeat_scores.csv"
            summary_path = args.outdir / "meta_multilabel_summary.csv"
            summary_json_path = args.outdir / "meta_multilabel_summary.json"

            repeat_scores_df.to_csv(repeat_path, index=False)
            summary_df.to_csv(summary_path, index=False)
            save_json(
                summary_json_path,
                {
                    "mode": "single_seed",
                    "seed": args.seed,
                    "margin": args.margin,
                    "nsyn": args.nsyn,
                    "alpha": args.alpha,
                    "n_splits": args.n_splits,
                    "n_repeats": args.n_repeats,
                    "n_binary_classifiers": n_binary_classifiers,
                    "feature_columns": feature_cols,
                    "target_columns": target_cols,
                    "summary_metrics": summary_df.to_dict(orient="records"),
                },
            )

        print(f"Real meta-dataset rows: {len(df)}")
        if df_synth is not None:
            print(f"Synthetic meta-dataset rows (train-only augmentation): {len(df_synth)}")
        print(f"Features ({len(feature_cols)}): {feature_cols}")
        print(f"Targets ({len(target_cols)}): {target_cols}")
        print(f"Binary Relevance classifiers trained per fold: {n_binary_classifiers} (one GaussianNB per label)")
        print(f"margin={args.margin}, nsyn={args.nsyn}, alpha={args.alpha}, seed={args.seed}")
        primary_row = summary_df.loc[summary_df["metric"] == PRIMARY_METRIC].iloc[0]
        print(
            f"Primary metric: {PRIMARY_METRIC}={primary_row['mean']:.6f} "
            f"({primary_row['optimization_direction']})"
        )
        if args.save:
            print(f"Saved repeat-level scores to: {repeat_path}")
            print(f"Saved summary metrics to: {summary_path}")
            print(f"Saved JSON summary to: {summary_json_path}")
        print("\nSummary (mean/std across repeats) on REAL rows:")
        print(summary_df.to_string(index=False))
        return

    seeds = parse_seeds(args)

    all_repeat: List[pd.DataFrame] = []
    all_summary_by_seed: List[pd.DataFrame] = []

    for s in seeds:
        rep_df, sum_df, n_binary_classifiers = evaluate_meta_learner_multilabel(
            df=df,
            df_synth=df_synth,
            margin=args.margin,
            nsyn=args.nsyn,
            alpha=args.alpha,
            feature_cols=feature_cols,
            target_cols=target_cols,
            n_splits=args.n_splits,
            n_repeats=args.n_repeats,
            seed=s,
        )
        rep_df.insert(0, "seed", s)
        sum_df.insert(0, "seed", s)

        all_repeat.append(rep_df)
        all_summary_by_seed.append(sum_df)

    repeat_scores_df = pd.concat(all_repeat, ignore_index=True)
    summary_by_seed_df = pd.concat(all_summary_by_seed, ignore_index=True)

    sweep_summary_df = (
        summary_by_seed_df.groupby("metric", as_index=False)
        .agg(
            mean_over_seeds=("mean", "mean"),
            std_over_seeds=("mean", safe_std),
            mean_within_seed_std=("std", lambda s: float(s.fillna(0.0).mean())),
        )
    )
    sweep_summary_df = finalize_metric_summary(sweep_summary_df)

    if args.save:
        args.outdir.mkdir(parents=True, exist_ok=True)
        repeat_path = args.outdir / "meta_multilabel_repeat_scores.csv"
        summary_by_seed_path = args.outdir / "meta_multilabel_summary_by_seed.csv"
        sweep_summary_path = args.outdir / "meta_multilabel_summary_seed_sweep.csv"
        summary_json_path = args.outdir / "meta_multilabel_summary.json"

        repeat_scores_df.to_csv(repeat_path, index=False)
        summary_by_seed_df.to_csv(summary_by_seed_path, index=False)
        sweep_summary_df.to_csv(sweep_summary_path, index=False)
        save_json(
            summary_json_path,
            {
                "mode": "seed_sweep",
                "seeds": seeds,
                "margin": args.margin,
                "nsyn": args.nsyn,
                "alpha": args.alpha,
                "n_splits": args.n_splits,
                "n_repeats": args.n_repeats,
                "n_binary_classifiers": n_binary_classifiers,
                "feature_columns": feature_cols,
                "target_columns": target_cols,
                "summary_by_seed": summary_by_seed_df.to_dict(orient="records"),
                "sweep_summary": sweep_summary_df.to_dict(orient="records"),
            },
        )

    print(f"Real meta-dataset rows: {len(df)}")
    if df_synth is not None:
        print(f"Synthetic meta-dataset rows (train-only augmentation): {len(df_synth)}")
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"Targets ({len(target_cols)}): {target_cols}")
    print(f"Binary Relevance classifiers trained per fold: {n_binary_classifiers} (one GaussianNB per label)")
    print(f"margin={args.margin}, nsyn={args.nsyn}, alpha={args.alpha}")
    print(f"Seed sweep: {seeds}")
    primary_row = sweep_summary_df.loc[sweep_summary_df["metric"] == PRIMARY_METRIC].iloc[0]
    print(
        f"Primary metric: {PRIMARY_METRIC}={primary_row['mean_over_seeds']:.6f} "
        f"({primary_row['optimization_direction']})"
    )
    if args.save:
        print(f"Saved repeat-level scores to: {repeat_path}")
        print(f"Saved seed-level summaries to: {summary_by_seed_path}")
        print(f"Saved sweep summary to: {sweep_summary_path}")
        print(f"Saved JSON summary to: {summary_json_path}")

    print("\nSeed-sweep summary (across seeds, using seed-level means):")
    print(sweep_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
