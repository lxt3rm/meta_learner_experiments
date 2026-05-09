#!/usr/bin/env python3
# Minimal change: add a synthetic meta-dataset that is ONLY appended to the TRAIN
# set in every fold. Test folds remain REAL-only and OOF scoring is computed on REAL rows only.
# python3 src/eval_meta.py --meta-dataset data/orig_meta_dataset.csv --synthetic-meta-dataset data/orig_syn_meta_dataset.csv --outdir outputs/orig_with_synth_margin_temp10_15 --margin --nsyn 15 --alpha 10 --seed 11 --n-seeds 10 --seed-step 1 --seed-sweep --save
# NEW: optional seed sweep for robustness.

"""
A. Evaluate no augmentation
python3 scripts/eval_meta.py \
  --meta-dataset results_meta/meta_dataset.csv \
  --seed-sweep \
  --save \
  --outdir outputs/no_aug

B. Evaluate uniform augmentation
python3 scripts/eval_meta.py \
  --meta-dataset results_meta/meta_dataset.csv \
  --synthetic-meta-dataset results_meta/syn_meta_dataset.csv \
  --seed-sweep \
  --nsyn 241 \
  --save \
  --outdir outputs/uniform_aug

C. Evaluate margin-based augmentation
python3 scripts/eval_meta.py \
  --meta-dataset results_meta/meta_dataset.csv \
  --synthetic-meta-dataset results_meta/syn_meta_dataset.csv \
  --seed-sweep \
  --margin \
  --nsyn 241 \
  --save \
  --outdir outputs/margin_aug
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import re

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


TARGET_ORDER_BY_PREFIX = {
    "r2_": ["r2_lr", "r2_knn", "r2_lasso", "r2_ridge", "r2_elasticnet"],
    "meta_": ["meta_lr", "meta_knn", "meta_lasso", "meta_ridge", "meta_elasticnet"],
}
FEATURE_NAME_PATTERN = re.compile(r"^(?:C|L|S|T)\d+$")
NON_FEATURE_PREFIXES = ("meta_", "r2_", "rank_")
NON_FEATURE_COLUMNS = {
    "dataset",
    "friedman_stat",
    "friedman_p_value",
    "critical_distance",
    "significant",
    "time_taken_sec",
}


def make_meta_regressor():
    """Return fixed baseline meta-regressor: scaled features + default SVR + scaled target."""
    feature_scaled_svr = Pipeline(
        [
            ("x_scaler", StandardScaler()),
            ("svr", SVR()),
        ]
    )
    return TransformedTargetRegressor(
        regressor=feature_scaled_svr,
        transformer=StandardScaler(),
    )


def pooled_oof_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute pooled OOF R^2 using the exact formula from the protocol."""
    y_bar = float(np.mean(y_true))
    numerator = float(np.sum((y_true - y_pred) ** 2))
    denominator = float(np.sum((y_true - y_bar) ** 2))
    if denominator == 0.0:
        return np.nan
    return 1.0 - (numerator / denominator)


def precompute_perp_dist(y_synth_by_target: dict[str, np.ndarray]) -> np.ndarray:
    # NOTE: margin defined wrt these two targets
    x, y = y_synth_by_target["r2_knn"], y_synth_by_target["r2_lr"]
    return np.abs(x - y) / np.sqrt(2)


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    e_x = np.exp(x - np.max(x))
    s = e_x.sum(axis=0)
    return e_x / s


def perp_dist_to_prob(perp_dist: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    prob = softmax(-alpha * perp_dist)
    # extra normalization for numerical safety
    prob = prob / prob.sum()
    return prob


def evaluate_meta_learner(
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
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Repeated K-fold OOF evaluation on REAL rows.
    If df_synth is provided, it is appended to the TRAIN set in every fold.
    """
    rng = np.random.default_rng(seed=seed)
    x_real = df[feature_cols].to_numpy()

    # Pre-extract synthetic arrays once (if any)
    if df_synth is not None:
        x_synth = df_synth[feature_cols].to_numpy()
        y_synth_by_target = {t: df_synth[t].to_numpy() for t in target_cols}

        perp_dist = precompute_perp_dist(y_synth_by_target)
        prob = perp_dist_to_prob(perp_dist, alpha=alpha)
    else:
        x_synth = None
        y_synth_by_target = None
        prob = None

    repeat_records: List[Dict[str, float]] = []

    for r in range(n_repeats):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed + r)

        per_target_oof: Dict[str, np.ndarray] = {
            target: np.full(shape=(len(df),), fill_value=np.nan, dtype=float)
            for target in target_cols
        }

        for train_idx, test_idx in kf.split(x_real):
            x_train_real, x_test_real = x_real[train_idx], x_real[test_idx]

            # Augment TRAIN features with synthetics (if provided)
            chosen_instances = None
            if x_synth is not None:
                n_instances = x_synth.shape[0]
                indices = np.arange(n_instances)

                # If nsyn > n_instances, must sample with replacement.
                replace_flag = nsyn > n_instances

                if margin:
                    if prob is None:
                        raise RuntimeError("Internal error: prob is None while margin=True.")
                    chosen_instances = rng.choice(
                        indices, size=nsyn, replace=replace_flag, p=prob
                    )
                else:
                    chosen_instances = rng.choice(
                        indices, size=nsyn, replace=replace_flag
                    )

                x_train_syn = x_synth[chosen_instances]
                x_train = np.vstack([x_train_real, x_train_syn])
            else:
                x_train = x_train_real

            for target in target_cols:
                y_real = df[target].to_numpy()
                y_train_real = y_real[train_idx]

                # Augment TRAIN targets with synthetics (if provided)
                if y_synth_by_target is not None:
                    if chosen_instances is None:
                        raise RuntimeError("Internal error: chosen_instances is None but y_synth_by_target exists.")
                    y_train_syn = y_synth_by_target[target][chosen_instances]
                    y_train = np.concatenate([y_train_real, y_train_syn])
                else:
                    y_train = y_train_real

                model = clone(make_meta_regressor())
                model.fit(x_train, y_train)

                # Predict ONLY on REAL test fold
                y_pred = model.predict(x_test_real)
                per_target_oof[target][test_idx] = y_pred

        repeat_result: Dict[str, float] = {"repeat": r + 1}
        for target in target_cols:
            y_true = df[target].to_numpy()
            y_pred = per_target_oof[target]
            if np.isnan(y_pred).any():
                raise RuntimeError(f"Missing OOF predictions for target '{target}' in repeat {r + 1}")
            repeat_result[target] = pooled_oof_r2(y_true, y_pred)
        repeat_records.append(repeat_result)

    repeat_scores_df = pd.DataFrame(repeat_records)

    summary_df = pd.DataFrame(
        {
            "target": target_cols,
            "mean_pooled_oof_r2": [repeat_scores_df[target].mean() for target in target_cols],
            "std_pooled_oof_r2": [repeat_scores_df[target].std(ddof=1) for target in target_cols],
        }
    )

    return repeat_scores_df, summary_df


def parse_seeds(args) -> List[int]:
    """Return list of seeds for evaluation based on CLI flags."""
    if args.seeds is not None and args.seeds.strip():
        parts = [p.strip() for p in args.seeds.split(",")]
        seeds = [int(p) for p in parts if p]
        if not seeds:
            raise ValueError("--seeds was provided but no valid integers were parsed.")
        return seeds

    # default sweep: seed, seed+step, ..., (n_seeds total)
    return [args.seed + i * args.seed_step for i in range(args.n_seeds)]


def infer_target_cols(df: pd.DataFrame, target_prefix: str) -> List[str]:
    target_cols = [col for col in df.columns if col.startswith(target_prefix)]
    if not target_cols:
        raise ValueError(
            f"No target columns found. Expected columns starting with '{target_prefix}'."
        )

    ordered_targets = [t for t in TARGET_ORDER_BY_PREFIX.get(target_prefix, []) if t in target_cols]
    remaining_targets = [t for t in target_cols if t not in ordered_targets]
    return ordered_targets + remaining_targets


def infer_feature_cols(df: pd.DataFrame, target_cols: List[str]) -> List[str]:
    explicit_feature_cols = [col for col in df.columns if FEATURE_NAME_PATTERN.match(col)]
    if explicit_feature_cols:
        return explicit_feature_cols

    excluded = set(target_cols) | NON_FEATURE_COLUMNS
    return [
        col
        for col in df.columns
        if (
            col not in excluded
            and not col.startswith(NON_FEATURE_PREFIXES)
            and pd.api.types.is_numeric_dtype(df[col])
        )
    ]


def load_meta_datasets(
    meta_dataset: Path,
    synthetic_meta_dataset: Optional[Path],
    target_prefix: str,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], List[str], List[str]]:
    df = pd.read_csv(meta_dataset)

    if "dataset" not in df.columns:
        raise ValueError("meta_dataset.csv must contain a 'dataset' column")

    target_cols = infer_target_cols(df, target_prefix=target_prefix)
    feature_cols = infer_feature_cols(df, target_cols=target_cols)
    if not feature_cols:
        raise ValueError("No feature columns found after excluding known target/metadata columns.")

    df_synth = None
    if synthetic_meta_dataset is not None:
        df_synth = pd.read_csv(synthetic_meta_dataset)
        missing_features = [c for c in feature_cols if c not in df_synth.columns]
        missing_targets = [c for c in target_cols if c not in df_synth.columns]
        if missing_features or missing_targets:
            raise ValueError(
                "Synthetic meta-dataset is missing required columns:\n"
                f"  Missing features: {missing_features}\n"
                f"  Missing targets:  {missing_targets}"
            )

    return df, df_synth, feature_cols, target_cols


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baseline meta-learner evaluation with repeated K-fold pooled OOF R^2"
    )
    parser.add_argument(
        "--meta-dataset",
        type=Path,
        default=Path("data/meta_dataset.csv"),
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
    parser.add_argument("--outdir", type=Path, default=Path("outputs"), help="Directory for evaluation outputs")

    # NEW: seed sweep
    parser.add_argument("--seed-sweep", action="store_true", help="Run evaluation over a sweep of seeds")
    parser.add_argument("--n-seeds", type=int, default=10, help="Number of seeds in sweep (if --seeds not provided)")
    parser.add_argument("--seed-step", type=int, default=1, help="Step size for sweep seeds")
    parser.add_argument("--seeds", type=str, default=None, help='Comma-separated explicit seeds, e.g. "11,21,31"')

    args = parser.parse_args()

    df, df_synth, feature_cols, target_cols = load_meta_datasets(
        meta_dataset=args.meta_dataset,
        synthetic_meta_dataset=args.synthetic_meta_dataset,
        target_prefix="r2_",
    )

    if args.n_splits > len(df):
        raise ValueError(f"n_splits={args.n_splits} cannot exceed number of rows={len(df)}")

    # ----- Run single seed or seed sweep -----
    if not args.seed_sweep:
        repeat_scores_df, summary_df = evaluate_meta_learner(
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
            repeat_path = args.outdir / "meta_learner_repeat_scores.csv"
            summary_path = args.outdir / "meta_learner_summary.csv"
            repeat_scores_df.to_csv(repeat_path, index=False)
            summary_df.to_csv(summary_path, index=False)

        print(f"Real meta-dataset rows: {len(df)}")
        if df_synth is not None:
            print(f"Synthetic meta-dataset rows (train-only augmentation): {len(df_synth)}")
        print(f"Features ({len(feature_cols)}): {feature_cols}")
        print(f"Targets ({len(target_cols)}): {target_cols}")
        print(f"margin={args.margin}, nsyn={args.nsyn}, alpha={args.alpha}, seed={args.seed}")
        if args.save:
            print(f"Saved repeat-level scores to: {repeat_path}")
            print(f"Saved summary scores to: {summary_path}")
        print("\nSummary (mean/std pooled OOF R^2) on REAL rows:")
        print(summary_df.to_string(index=False))
        return

    # Seed sweep mode
    seeds = parse_seeds(args)

    all_repeat: List[pd.DataFrame] = []
    all_summary: List[pd.DataFrame] = []

    for s in seeds:
        rep_df, sum_df = evaluate_meta_learner(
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
        all_summary.append(sum_df)

    repeat_scores_df = pd.concat(all_repeat, ignore_index=True)
    summary_by_seed_df = pd.concat(all_summary, ignore_index=True)

    # Aggregate across seeds (using seed-level means)
    sweep_summary_df = (
        summary_by_seed_df
        .groupby("target", as_index=False)
        .agg(
            mean_over_seeds=("mean_pooled_oof_r2", "mean"),
            std_over_seeds=("mean_pooled_oof_r2", "std"),
            mean_within_seed_std=("std_pooled_oof_r2", "mean"),
        )
    )

    if args.save:
        args.outdir.mkdir(parents=True, exist_ok=True)
        repeat_path = args.outdir / "meta_learner_repeat_scores.csv"
        summary_by_seed_path = args.outdir / "meta_learner_summary_by_seed.csv"
        sweep_summary_path = args.outdir / "meta_learner_summary_seed_sweep.csv"

        repeat_scores_df.to_csv(repeat_path, index=False)
        summary_by_seed_df.to_csv(summary_by_seed_path, index=False)
        sweep_summary_df.to_csv(sweep_summary_path, index=False)

    print(f"Real meta-dataset rows: {len(df)}")
    if df_synth is not None:
        print(f"Synthetic meta-dataset rows (train-only augmentation): {len(df_synth)}")
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"Targets ({len(target_cols)}): {target_cols}")
    print(f"margin={args.margin}, nsyn={args.nsyn}, alpha={args.alpha}")
    print(f"Seed sweep: {seeds}")
    if args.save:
        print(f"Saved repeat-level scores to: {repeat_path}")
        print(f"Saved seed-level summaries to: {summary_by_seed_path}")
        print(f"Saved sweep summary to: {sweep_summary_path}")

    print("\nSeed-sweep summary (across seeds, using seed-level means):")
    print(sweep_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
