#!/usr/bin/env python3
"""
Plot meta-learning learning curves for either:
1) the multi-label evaluation formulation, or
2) the original regression formulation that predicts candidate-model R^2 values.

The regression path mirrors scripts/eval_meta.py.
The multi-label path mirrors scripts/eval_meta_multilabel.py.

Example usage:
python3 scripts/plot_learning_curve.py \
  --task-type multilabel \
  --meta-dataset results_meta/meta_dataset.csv \
  --synthetic-meta-dataset results_meta/syn_meta_dataset.csv \
  --nsyn-values 0,20,40,60,80,100,124 \
  --outdir outputs/learning_curve_multilabel

python3 scripts/plot_learning_curve.py \
  --task-type regression \
  --meta-dataset results_meta/meta_dataset.csv \
  --synthetic-meta-dataset results_meta/syn_meta_dataset.csv \
  --nsyn-values 0,20,40,60,80,100,124 \
  --outdir outputs/learning_curve_regression
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from eval_meta import evaluate_meta_learner, load_meta_datasets, parse_seeds
from eval_meta_multilabel import (
    LOWER_IS_BETTER_METRICS,
    METRIC_ORDER,
    PRIMARY_METRIC,
    evaluate_meta_learner_multilabel,
)

# ---------------------------------------------------------------------------
# Publication-quality style configuration
#
# Typography: Serif (Times New Roman / DejaVu Serif) to match the arxiv
# LaTeX class body font.  Font sizes are tuned for arXiv single-column
# figures (6.5 in full-width, 3.25 in half-width) so that text remains
# legible at print size.
#
# Colors: Paul Tol "muted" palette — optimized for colorblind accessibility
# (deuteranopia, protanopia, tritanopia) and greyscale legibility.  Each
# strategy additionally uses a distinct line style so curves can be
# distinguished without color.
#
# Layout: open-box axes (top/right spines removed, inward ticks) following
# the convention of most recent ML publications.  Figures are saved as both
# PDF (vector, for the paper) and PNG (300 dpi raster, for previewing).
#
# See PLOT_STYLE_GUIDE.md for the full paper-wide standard.
# ---------------------------------------------------------------------------

# -- Colorblind-safe palette (Paul Tol "muted") ----------------------------
_COLOR_TEAL = "#44AA99"
_COLOR_ORANGE = "#CC6677"
_COLOR_BLUE = "#332288"

# -- Per-strategy visual encoding (color + line style for greyscale) --------
STYLE_BY_STRATEGY = {
    "no_augmentation": {
        "color": _COLOR_BLUE,
        "linestyle": "-",
        "marker": "o",
        "label": "No Augmentation",
    },
    "uniform": {
        "color": _COLOR_TEAL,
        "linestyle": "--",
        "marker": "s",
        "label": "Uniform",
    },
    "margin_based": {
        "color": _COLOR_ORANGE,
        "linestyle": "-.",
        "marker": "^",
        "label": "Margin-Based",
    },
}

# -- Figure dimensions (inches) conforming to arXiv single-column layout ----
FIG_FULL_WIDTH = 6.5        # arXiv single-column text width
FIG_HALF_WIDTH = 3.25       # for side-by-side figures
FIG_GOLDEN_H = FIG_FULL_WIDTH / 1.618  # ≈ 4.02 in

# -- matplotlib rcParams (applied once at import time) ----------------------
_rc_params: Dict[str, object] = {
    # Typography — serif to match arxiv LaTeX class body font
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    # Lines and markers
    "axes.linewidth": 1.2,
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
    # Export quality
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    # Disable default color cycle — we use explicit per-strategy colors
    "axes.prop_cycle": mpl.cycler(color=[_COLOR_BLUE, _COLOR_TEAL, _COLOR_ORANGE]),
    # Spines — open-box style
    "axes.spines.top": False,
    "axes.spines.right": False,
    # Clean tick style
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    # Grid (disabled by default)
    "axes.grid": False,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
    # Colormap
    "image.cmap": "viridis",
}
mpl.rcParams.update(_rc_params)


TASK_TYPE_MULTILABEL = "multilabel"
TASK_TYPE_REGRESSION = "regression"
STRATEGY_ORDER = ["no_augmentation", "uniform", "margin_based"]


def parse_nsyn_values(text: str) -> List[int]:
    parts = [p.strip() for p in text.split(",")]
    values = [int(p) for p in parts if p]
    if not values:
        raise ValueError("No valid nsyn values were parsed.")
    if any(v < 0 for v in values):
        raise ValueError("All nsyn values must be non-negative.")
    return sorted(set(values))


def build_default_nsyn_values(total_synth_rows: int, step: int = 20) -> List[int]:
    if total_synth_rows <= 0:
        raise ValueError(
            "The synthetic meta-dataset is empty, so default nsyn values cannot be derived."
        )
    if step <= 0:
        raise ValueError("step must be positive when building default nsyn values.")
    if total_synth_rows < step:
        return [total_synth_rows]

    values = list(range(step, total_synth_rows + 1, step))
    if values[-1] != total_synth_rows:
        values.append(total_synth_rows)
    return values


def build_seed_namespace(args):
    class SeedArgs:
        def __init__(self, seed, n_seeds, seed_step, seeds):
            self.seed = seed
            self.n_seeds = n_seeds
            self.seed_step = seed_step
            self.seeds = seeds

    return SeedArgs(args.seed, args.n_seeds, args.seed_step, args.seeds)


def validate_args(args, nsyn_values: List[int]) -> None:
    if args.n_splits <= 1:
        raise ValueError("--n-splits must be at least 2.")
    if args.n_repeats <= 0:
        raise ValueError("--n-repeats must be positive.")
    if any(n > 0 for n in nsyn_values) and args.synthetic_meta_dataset is None:
        raise ValueError(
            "--synthetic-meta-dataset is required when any --nsyn-values entry is greater than 0."
        )


def resolve_nsyn_values(
    nsyn_values_arg: Optional[str],
    df_synth: Optional[pd.DataFrame],
) -> List[int]:
    if nsyn_values_arg is not None:
        return parse_nsyn_values(nsyn_values_arg)

    if df_synth is None:
        raise ValueError(
            "--nsyn-values was not provided, so --synthetic-meta-dataset is required "
            "to derive default synthetic sample sizes."
        )

    nsyn_values = build_default_nsyn_values(total_synth_rows=len(df_synth), step=20)
    print(
        "Auto-derived nsyn values from the synthetic meta-dataset "
        f"({len(df_synth)} rows): {nsyn_values}"
    )
    return nsyn_values


def load_task_datasets(
    task_type: str,
    meta_dataset: Path,
    synthetic_meta_dataset: Optional[Path],
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], List[str], List[str]]:
    target_prefix = "meta_" if task_type == TASK_TYPE_MULTILABEL else "r2_"
    return load_meta_datasets(
        meta_dataset=meta_dataset,
        synthetic_meta_dataset=synthetic_meta_dataset,
        target_prefix=target_prefix,
    )


def summarize_multilabel_result(
    summary_by_seed_df: pd.DataFrame,
    sweep_summary_df: pd.DataFrame,
) -> Dict[str, object]:
    primary_metric_row = sweep_summary_df.loc[sweep_summary_df["metric"] == PRIMARY_METRIC].iloc[0]
    return {
        "primary_metric": PRIMARY_METRIC,
        "primary_mean": float(primary_metric_row["mean_over_seeds"]),
        "primary_std_over_seeds": float(primary_metric_row["std_over_seeds"]),
        "primary_mean_within_seed_std": float(primary_metric_row["mean_within_seed_std"]),
        "optimization_direction": str(primary_metric_row["optimization_direction"]),
        "summary_by_seed_df": summary_by_seed_df,
        "metric_summary_df": sweep_summary_df,
    }


def evaluate_multilabel_setting(
    df: pd.DataFrame,
    df_synth: Optional[pd.DataFrame],
    feature_cols: List[str],
    target_cols: List[str],
    seeds: List[int],
    n_splits: int,
    n_repeats: int,
    margin: bool,
    nsyn: int,
    alpha: float,
) -> Dict[str, object]:
    all_summary = []

    for seed in seeds:
        _, summary_df, _ = evaluate_meta_learner_multilabel(
            df=df,
            df_synth=df_synth,
            margin=margin,
            nsyn=nsyn,
            alpha=alpha,
            feature_cols=feature_cols,
            target_cols=target_cols,
            n_splits=n_splits,
            n_repeats=n_repeats,
            seed=seed,
        )
        summary_df = summary_df.copy()
        summary_df.insert(0, "seed", seed)
        all_summary.append(summary_df)

    summary_by_seed_df = pd.concat(all_summary, ignore_index=True)
    sweep_summary_df = (
        summary_by_seed_df.groupby(["metric", "is_primary", "optimization_direction"], as_index=False)
        .agg(
            mean_over_seeds=("mean", "mean"),
            std_over_seeds=("mean", "std"),
            mean_within_seed_std=("std", "mean"),
        )
    )
    sweep_summary_df["std_over_seeds"] = sweep_summary_df["std_over_seeds"].fillna(0.0)
    sweep_summary_df["mean_within_seed_std"] = sweep_summary_df["mean_within_seed_std"].fillna(0.0)

    return summarize_multilabel_result(summary_by_seed_df, sweep_summary_df)


def summarize_regression_result(
    summary_by_seed_df: pd.DataFrame,
    sweep_summary_df: pd.DataFrame,
) -> Dict[str, object]:
    primary_metric = "mean_target_pooled_oof_r2"
    seed_level_primary_df = (
        summary_by_seed_df.groupby("seed", as_index=False)
        .agg(
            mean_target_pooled_oof_r2=("mean_pooled_oof_r2", "mean"),
            mean_within_seed_std=("std_pooled_oof_r2", "mean"),
        )
    )
    primary_metric_row = pd.Series(
        {
            "mean_over_seeds": float(seed_level_primary_df["mean_target_pooled_oof_r2"].mean()),
            "std_over_seeds": float(seed_level_primary_df["mean_target_pooled_oof_r2"].std(ddof=1))
            if len(seed_level_primary_df) > 1
            else 0.0,
            "mean_within_seed_std": float(seed_level_primary_df["mean_within_seed_std"].mean()),
            "optimization_direction": "higher_is_better",
        }
    )
    return {
        "primary_metric": primary_metric,
        "primary_mean": float(primary_metric_row["mean_over_seeds"]),
        "primary_std_over_seeds": float(primary_metric_row["std_over_seeds"]),
        "primary_mean_within_seed_std": float(primary_metric_row["mean_within_seed_std"]),
        "optimization_direction": str(primary_metric_row["optimization_direction"]),
        "summary_by_seed_df": summary_by_seed_df,
        "metric_summary_df": sweep_summary_df,
    }


def evaluate_regression_setting(
    df: pd.DataFrame,
    df_synth: Optional[pd.DataFrame],
    feature_cols: List[str],
    target_cols: List[str],
    seeds: List[int],
    n_splits: int,
    n_repeats: int,
    margin: bool,
    nsyn: int,
    alpha: float,
) -> Dict[str, object]:
    all_summary = []

    for seed in seeds:
        _, summary_df = evaluate_meta_learner(
            df=df,
            df_synth=df_synth,
            margin=margin,
            nsyn=nsyn,
            alpha=alpha,
            feature_cols=feature_cols,
            target_cols=target_cols,
            n_splits=n_splits,
            n_repeats=n_repeats,
            seed=seed,
        )
        summary_df = summary_df.copy()
        summary_df.insert(0, "seed", seed)
        all_summary.append(summary_df)

    summary_by_seed_df = pd.concat(all_summary, ignore_index=True)
    sweep_summary_df = (
        summary_by_seed_df.groupby("target", as_index=False)
        .agg(
            mean_over_seeds=("mean_pooled_oof_r2", "mean"),
            std_over_seeds=("mean_pooled_oof_r2", "std"),
            mean_within_seed_std=("std_pooled_oof_r2", "mean"),
        )
    )
    sweep_summary_df["std_over_seeds"] = sweep_summary_df["std_over_seeds"].fillna(0.0)
    sweep_summary_df["mean_within_seed_std"] = sweep_summary_df["mean_within_seed_std"].fillna(0.0)

    return summarize_regression_result(summary_by_seed_df, sweep_summary_df)


def make_curve_row(
    strategy: str,
    nsyn: int,
    result: Dict[str, object],
) -> Dict[str, object]:
    primary_metric = str(result["primary_metric"])
    primary_mean = float(result["primary_mean"])
    primary_std_over_seeds = float(result["primary_std_over_seeds"])
    primary_mean_within_seed_std = float(result["primary_mean_within_seed_std"])
    optimization_direction = str(result["optimization_direction"])

    return {
        "strategy": strategy,
        "nsyn": nsyn,
        "primary_metric": primary_metric,
        "mean_primary_score_over_seeds": primary_mean,
        "std_primary_score_over_seeds": primary_std_over_seeds,
        "mean_within_seed_std": primary_mean_within_seed_std,
        "optimization_direction": optimization_direction,
    }


def append_metric_rows(
    rows_metric: List[pd.DataFrame],
    result: Dict[str, object],
    strategy: str,
    nsyn: int,
) -> None:
    tmp = result["metric_summary_df"].copy()
    tmp.insert(0, "strategy", strategy)
    tmp.insert(1, "nsyn", nsyn)
    rows_metric.append(tmp)


def run_multilabel_learning_curve(
    df: pd.DataFrame,
    df_synth: Optional[pd.DataFrame],
    feature_cols: List[str],
    target_cols: List[str],
    seeds: List[int],
    nsyn_values: List[int],
    n_splits: int,
    n_repeats: int,
    alpha: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows_curve: List[Dict[str, object]] = []
    rows_metric: List[pd.DataFrame] = []

    no_aug_result = evaluate_multilabel_setting(
        df=df,
        df_synth=None,
        feature_cols=feature_cols,
        target_cols=target_cols,
        seeds=seeds,
        n_splits=n_splits,
        n_repeats=n_repeats,
        margin=False,
        nsyn=0,
        alpha=alpha,
    )

    for nsyn in nsyn_values:
        rows_curve.append(make_curve_row("no_augmentation", nsyn, no_aug_result))
        append_metric_rows(rows_metric, no_aug_result, "no_augmentation", nsyn)

    for nsyn in [n for n in nsyn_values if n > 0]:
        print(f"[multilabel] Evaluating uniform augmentation with nsyn={nsyn} ...")
        uniform_result = evaluate_multilabel_setting(
            df=df,
            df_synth=df_synth,
            feature_cols=feature_cols,
            target_cols=target_cols,
            seeds=seeds,
            n_splits=n_splits,
            n_repeats=n_repeats,
            margin=False,
            nsyn=nsyn,
            alpha=alpha,
        )
        rows_curve.append(make_curve_row("uniform", nsyn, uniform_result))
        append_metric_rows(rows_metric, uniform_result, "uniform", nsyn)

        print(f"[multilabel] Evaluating margin-based augmentation with nsyn={nsyn} ...")
        margin_result = evaluate_multilabel_setting(
            df=df,
            df_synth=df_synth,
            feature_cols=feature_cols,
            target_cols=target_cols,
            seeds=seeds,
            n_splits=n_splits,
            n_repeats=n_repeats,
            margin=True,
            nsyn=nsyn,
            alpha=alpha,
        )
        rows_curve.append(make_curve_row("margin_based", nsyn, margin_result))
        append_metric_rows(rows_metric, margin_result, "margin_based", nsyn)

    curve_df = pd.DataFrame(rows_curve).sort_values(["strategy", "nsyn"]).reset_index(drop=True)
    metric_df = pd.concat(rows_metric, ignore_index=True)
    return curve_df, metric_df


def run_regression_learning_curve(
    df: pd.DataFrame,
    df_synth: Optional[pd.DataFrame],
    feature_cols: List[str],
    target_cols: List[str],
    seeds: List[int],
    nsyn_values: List[int],
    n_splits: int,
    n_repeats: int,
    alpha: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows_curve: List[Dict[str, object]] = []
    rows_metric: List[pd.DataFrame] = []

    no_aug_result = evaluate_regression_setting(
        df=df,
        df_synth=None,
        feature_cols=feature_cols,
        target_cols=target_cols,
        seeds=seeds,
        n_splits=n_splits,
        n_repeats=n_repeats,
        margin=False,
        nsyn=0,
        alpha=alpha,
    )

    for nsyn in nsyn_values:
        rows_curve.append(make_curve_row("no_augmentation", nsyn, no_aug_result))
        append_metric_rows(rows_metric, no_aug_result, "no_augmentation", nsyn)

    for nsyn in [n for n in nsyn_values if n > 0]:
        print(f"[regression] Evaluating uniform augmentation with nsyn={nsyn} ...")
        uniform_result = evaluate_regression_setting(
            df=df,
            df_synth=df_synth,
            feature_cols=feature_cols,
            target_cols=target_cols,
            seeds=seeds,
            n_splits=n_splits,
            n_repeats=n_repeats,
            margin=False,
            nsyn=nsyn,
            alpha=alpha,
        )
        rows_curve.append(make_curve_row("uniform", nsyn, uniform_result))
        append_metric_rows(rows_metric, uniform_result, "uniform", nsyn)

        print(f"[regression] Evaluating margin-based augmentation with nsyn={nsyn} ...")
        margin_result = evaluate_regression_setting(
            df=df,
            df_synth=df_synth,
            feature_cols=feature_cols,
            target_cols=target_cols,
            seeds=seeds,
            n_splits=n_splits,
            n_repeats=n_repeats,
            margin=True,
            nsyn=nsyn,
            alpha=alpha,
        )
        rows_curve.append(make_curve_row("margin_based", nsyn, margin_result))
        append_metric_rows(rows_metric, margin_result, "margin_based", nsyn)

    curve_df = pd.DataFrame(rows_curve).sort_values(["strategy", "nsyn"]).reset_index(drop=True)
    metric_df = pd.concat(rows_metric, ignore_index=True)
    return curve_df, metric_df


MULTILABEL_METRIC_LABELS = {
    "hamming_loss": {
        "metric_name": "hamming_loss",
        "y_label": "Hamming Loss (↓ lower is better)",
        "title": "Multi-Label Learning Curve — Hamming Loss",
        "plot_name": "learning_curve_multilabel_hamming_loss.png",
        "curve_csv_name": "learning_curve_multilabel_hamming_loss_overall.csv",
        "best_csv_name": "learning_curve_multilabel_hamming_loss_best_by_nsyn.csv",
        "lower_is_better": True,
    },
    "subset_accuracy": {
        "metric_name": "subset_accuracy",
        "y_label": "Subset Accuracy",
        "title": "Multi-Label Learning Curve — Subset Accuracy",
        "plot_name": "learning_curve_multilabel_subset_accuracy.png",
        "curve_csv_name": "learning_curve_multilabel_subset_accuracy_overall.csv",
        "best_csv_name": "learning_curve_multilabel_subset_accuracy_best_by_nsyn.csv",
        "lower_is_better": False,
    },
}


def task_labels(task_type: str) -> Dict[str, str]:
    if task_type == TASK_TYPE_MULTILABEL:
        return {
            "metric_name": PRIMARY_METRIC,
            "y_label": "Hamming Loss (↓ lower is better)",
            "title": "Multi-Label Learning Curve — Hamming Loss",
            "plot_name": "learning_curve_multilabel_hamming_loss.png",
            "curve_csv_name": "learning_curve_multilabel_hamming_loss_overall.csv",
            "metric_csv_name": "learning_curve_multilabel_metrics.csv",
            "best_csv_name": "learning_curve_multilabel_hamming_loss_best_by_nsyn.csv",
        }

    return {
        "metric_name": "mean_target_pooled_oof_r2",
        "y_label": "Pooled OOF R²",
        "title": "Regression Learning Curve — Pooled OOF R²",
        "plot_name": "learning_curve_regression_pooled_oof_r2.png",
        "curve_csv_name": "learning_curve_regression_pooled_oof_r2_overall.csv",
        "metric_csv_name": "learning_curve_regression_target_metrics.csv",
        "best_csv_name": "learning_curve_regression_pooled_oof_r2_best_by_nsyn.csv",
        "target_curve_csv_name": "learning_curve_regression_target_curves.csv",
    }


def sort_curve_df(curve_df: pd.DataFrame) -> pd.DataFrame:
    strategy_rank = {name: idx for idx, name in enumerate(STRATEGY_ORDER)}
    curve_df = curve_df.copy()
    curve_df["strategy_rank"] = curve_df["strategy"].map(strategy_rank)
    curve_df = curve_df.sort_values(["strategy_rank", "nsyn"], kind="stable").drop(columns=["strategy_rank"])
    return curve_df.reset_index(drop=True)


def plot_curve(curve_df: pd.DataFrame, task_type: str, output_path: Path) -> None:
    labels = task_labels(task_type)
    plot_strategy_curves(
        curve_df=curve_df,
        output_path=output_path,
        y_col="mean_primary_score_over_seeds",
        y_std_col="std_primary_score_over_seeds",
        y_label=labels["y_label"],
        title=labels["title"],
    )


def _apply_clean_axes(ax: plt.Axes) -> None:
    """Apply open-box style: remove top/right spines, inward ticks."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", direction="in", top=False, right=False)


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Save as both PNG and PDF side-by-side in the same directory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")


def plot_strategy_curves(
    curve_df: pd.DataFrame,
    output_path: Path,
    y_col: str,
    y_std_col: str,
    y_label: str,
    title: str,
) -> None:
    fig_w = FIG_FULL_WIDTH
    fig_h = FIG_GOLDEN_H
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    for strategy in STRATEGY_ORDER:
        sub = curve_df[curve_df["strategy"] == strategy].sort_values("nsyn")
        if sub.empty:
            continue

        style = STYLE_BY_STRATEGY[strategy]
        mean_scores = sub[y_col]
        std_scores = sub[y_std_col]

        ax.fill_between(
            sub["nsyn"],
            mean_scores - std_scores,
            mean_scores + std_scores,
            color=style["color"],
            alpha=0.18,
            linewidth=0,
        )
        ax.plot(
            sub["nsyn"],
            mean_scores,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            label=f"{style['label']} (mean ± 1 SD)",
        )

    ax.set_xlabel("Number of synthetic samples per training fold")
    ax.set_ylabel(y_label)
    ax.set_title(title, pad=8)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.35)
    _apply_clean_axes(ax)
    ax.legend(loc="best", frameon=False)

    _save_figure(fig, output_path)
    plt.close(fig)


def build_regression_target_curve_df(metric_df: pd.DataFrame) -> pd.DataFrame:
    target_curve_df = metric_df.copy()
    target_curve_df = target_curve_df.rename(
        columns={
            "target": "regression_target",
            "mean_over_seeds": "mean_target_score_over_seeds",
            "std_over_seeds": "std_target_score_over_seeds",
        }
    )
    return target_curve_df


def save_regression_target_plots(metric_df: pd.DataFrame, outdir: Path) -> List[Path]:
    target_curve_df = build_regression_target_curve_df(metric_df)
    target_curve_csv = outdir / task_labels(TASK_TYPE_REGRESSION)["target_curve_csv_name"]
    target_curve_df.to_csv(target_curve_csv, index=False)

    saved_paths = [target_curve_csv]
    for target in target_curve_df["regression_target"].drop_duplicates().tolist():
        target_df = target_curve_df[target_curve_df["regression_target"] == target].copy()
        plot_path = outdir / f"learning_curve_regression_{target}.png"
        plot_strategy_curves(
            curve_df=target_df,
            output_path=plot_path,
            y_col="mean_target_score_over_seeds",
            y_std_col="std_target_score_over_seeds",
            y_label=f"Pooled OOF R² ({target})",
            title=f"Regression Learning Curve — {target}",
        )
        saved_paths.append(plot_path)

    return saved_paths


def save_multilabel_metric_plots(
    metric_df: pd.DataFrame,
    outdir: Path,
) -> List[Path]:
    """Generate a separate learning-curve plot and CSV for each multi-label metric."""
    saved_paths: List[Path] = []

    for metric_name in METRIC_ORDER:
        labels = MULTILABEL_METRIC_LABELS[metric_name]
        sub = metric_df[metric_df["metric"] == metric_name].copy()
        if sub.empty:
            continue

        # Build a curve-style DataFrame with strategy × nsyn rows
        curve_df = sub.rename(columns={
            "mean_over_seeds": "mean_primary_score_over_seeds",
            "std_over_seeds": "std_primary_score_over_seeds",
        })
        curve_df["primary_metric"] = metric_name
        direction = "lower_is_better" if labels["lower_is_better"] else "higher_is_better"
        curve_df["optimization_direction"] = direction
        curve_df = sort_curve_df(curve_df)

        # Save CSV
        csv_path = outdir / labels["curve_csv_name"]
        curve_df.to_csv(csv_path, index=False)
        saved_paths.append(csv_path)

        # Save best-by-nsyn CSV
        best_df = best_rows_by_nsyn(curve_df)
        best_csv_path = outdir / labels["best_csv_name"]
        best_df.to_csv(best_csv_path, index=False)
        saved_paths.append(best_csv_path)

        # Plot
        plot_path = outdir / labels["plot_name"]
        plot_strategy_curves(
            curve_df=curve_df,
            output_path=plot_path,
            y_col="mean_primary_score_over_seeds",
            y_std_col="std_primary_score_over_seeds",
            y_label=labels["y_label"],
            title=labels["title"],
        )
        saved_paths.append(plot_path)

    return saved_paths


def best_rows_by_nsyn(curve_df: pd.DataFrame) -> pd.DataFrame:
    direction = curve_df["optimization_direction"].iloc[0]
    ascending = direction == "lower_is_better"
    return (
        curve_df.sort_values(
            ["nsyn", "mean_primary_score_over_seeds", "strategy"],
            ascending=[True, ascending, True],
            kind="stable",
        )
        .groupby("nsyn", as_index=False)
        .first()
    )


def print_summary(curve_df: pd.DataFrame, task_type: str) -> None:
    labels = task_labels(task_type)
    print("\nLearning-curve summary:")
    for strategy in STRATEGY_ORDER:
        sub = curve_df[curve_df["strategy"] == strategy].sort_values("nsyn")
        if sub.empty:
            continue
        print(f"\n{STYLE_BY_STRATEGY[strategy]['label']}:")
        for _, row in sub.iterrows():
            print(
                f"  nsyn={int(row['nsyn']):>4} | "
                f"{labels['metric_name']}={row['mean_primary_score_over_seeds']:.6f} "
                f"+/- {row['std_primary_score_over_seeds']:.6f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot meta-learning learning curves for either the multi-label or regression formulation."
    )
    parser.add_argument(
        "--task-type",
        choices=[TASK_TYPE_MULTILABEL, TASK_TYPE_REGRESSION],
        default=TASK_TYPE_MULTILABEL,
        help="Which evaluation pipeline to run.",
    )
    parser.add_argument(
        "--meta-dataset",
        type=Path,
        required=True,
        help="Path to the real meta-dataset CSV.",
    )
    parser.add_argument(
        "--synthetic-meta-dataset",
        type=Path,
        default=None,
        help="Optional path to the synthetic meta-dataset CSV. Required when any nsyn > 0.",
    )
    parser.add_argument(
        "--nsyn-values",
        type=str,
        default=None,
        help=(
            'Optional comma-separated synthetic sample sizes, e.g. "0,20,40,60,80,100,124". '
            "If omitted, the script derives defaults from the loaded synthetic meta-dataset "
            "as 20, 40, 60, ... up to the full row count, including the final row count even "
            "when it is not divisible by 20."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=10.0,
        help="Temperature for margin-based sampling.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=10,
        help="Number of folds for K-fold CV.",
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=10,
        help="Number of repeats for repeated K-fold CV.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=11,
        help="Base random seed.",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=10,
        help="Number of seeds in the seed sweep if --seeds is not provided.",
    )
    parser.add_argument(
        "--seed-step",
        type=int,
        default=1,
        help="Step size between sweep seeds.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help='Explicit seeds, e.g. "11,21,31".',
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        required=True,
        help="Directory to save outputs.",
    )

    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    df, df_synth, feature_cols, target_cols = load_task_datasets(
        task_type=args.task_type,
        meta_dataset=args.meta_dataset,
        synthetic_meta_dataset=args.synthetic_meta_dataset,
    )
    nsyn_values = resolve_nsyn_values(args.nsyn_values, df_synth)
    validate_args(args, nsyn_values)
    if args.n_splits > len(df):
        raise ValueError(f"n_splits={args.n_splits} cannot exceed number of rows={len(df)}")

    seeds = parse_seeds(build_seed_namespace(args))

    print(f"Task type: {args.task_type}")
    print(f"Real meta-dataset rows: {len(df)}")
    if df_synth is not None:
        print(f"Synthetic meta-dataset rows: {len(df_synth)}")
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"Targets ({len(target_cols)}): {target_cols}")
    print(f"Seed sweep: {seeds}")
    print(f"Resolved nsyn values: {nsyn_values}")

    if args.task_type == TASK_TYPE_MULTILABEL:
        curve_df, metric_df = run_multilabel_learning_curve(
            df=df,
            df_synth=df_synth,
            feature_cols=feature_cols,
            target_cols=target_cols,
            seeds=seeds,
            nsyn_values=nsyn_values,
            n_splits=args.n_splits,
            n_repeats=args.n_repeats,
            alpha=args.alpha,
        )
    else:
        curve_df, metric_df = run_regression_learning_curve(
            df=df,
            df_synth=df_synth,
            feature_cols=feature_cols,
            target_cols=target_cols,
            seeds=seeds,
            nsyn_values=nsyn_values,
            n_splits=args.n_splits,
            n_repeats=args.n_repeats,
            alpha=args.alpha,
        )

    curve_df = sort_curve_df(curve_df)
    labels = task_labels(args.task_type)

    curve_csv = args.outdir / labels["curve_csv_name"]
    metric_csv = args.outdir / labels["metric_csv_name"]
    best_csv = args.outdir / labels["best_csv_name"]
    plot_path = args.outdir / labels["plot_name"]

    curve_df.to_csv(curve_csv, index=False)
    metric_df.to_csv(metric_csv, index=False)
    best_df = best_rows_by_nsyn(curve_df)
    best_df.to_csv(best_csv, index=False)
    plot_curve(curve_df, args.task_type, plot_path)

    extra_outputs: List[Path] = []
    if args.task_type == TASK_TYPE_REGRESSION:
        extra_outputs = save_regression_target_plots(metric_df, args.outdir)
    elif args.task_type == TASK_TYPE_MULTILABEL:
        extra_outputs = save_multilabel_metric_plots(metric_df, args.outdir)

    print_summary(curve_df, args.task_type)
    print("\nDone.")
    print(f"Saved curve data to: {curve_csv}")
    print(f"Saved metric summary data to: {metric_csv}")
    print(f"Saved best-by-nsyn summary to: {best_csv}")
    print(f"Saved plot to: {plot_path}")
    for path in extra_outputs:
        print(f"Saved output to: {path}")


if __name__ == "__main__":
    main()
