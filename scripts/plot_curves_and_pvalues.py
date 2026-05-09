#!/usr/bin/env python3
"""
Generate all paper figures for the §1.5 KDD revision in one pass:

  4a. Learning curves -- one PDF per metric (4 total).
  4b. Combined 2x2 grid of learning curves (1 PDF, optional but produced).
  4c. p-value evolution along the curve, one PDF per metric (4 total, log y).
  4d. Combined 2x2 grid of p-value plots (1 PDF, optional).

Reads:
  * three per-method per-seed score CSVs (no_aug, uniform, margin) from run_eval.py
  * pvalues_h2.csv from compute_pvalues.py

Style is inherited from plot_learning_curve.py (Paul Tol palette, serif font,
open-box axes, arXiv single-column dimensions).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Importing applies matplotlib rcParams and gives us the existing palette.
from plot_learning_curve import (
    FIG_FULL_WIDTH,
    FIG_GOLDEN_H,
    STYLE_BY_STRATEGY,
    _apply_clean_axes,
)

# Map run_eval.py method names to plot_learning_curve.py strategy keys.
METHOD_TO_STRATEGY = {
    "no_aug": "no_augmentation",
    "uniform": "uniform",
    "margin": "margin_based",
}
METHOD_PLOT_ORDER = ["no_aug", "uniform", "margin"]

METRIC_ORDER = ["r2", "hamming", "subset_acc", "partial_acc"]
METRIC_DISPLAY: Dict[str, Dict[str, object]] = {
    "r2": {
        "title": "Mean Pooled OOF R²",
        "y_label": "Mean Pooled OOF R² (↑)",
        "lower_is_better": False,
    },
    "hamming": {
        "title": "Hamming Loss",
        "y_label": "Hamming Loss (↓)",
        "lower_is_better": True,
    },
    "subset_acc": {
        "title": "Subset Accuracy",
        "y_label": "Subset Accuracy (↑)",
        "lower_is_better": False,
    },
    "partial_acc": {
        "title": "Partial Label Accuracy",
        "y_label": "Partial Label Accuracy (↑)",
        "lower_is_better": False,
    },
}


# ---------- shared helpers ------------------------------------------------------

def _save_pdf(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def load_scores(paths: List[Path]) -> pd.DataFrame:
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def aggregate_curve(scores: pd.DataFrame) -> pd.DataFrame:
    """Per (method, metric, train_size): mean and standard error across seed-level means.

    Each row in `scores` is one seed-level score (one number per seed, already
    averaged over the 10 repeats × 10 folds inside run_eval.py). We therefore
    compute SE as SD(seed-level scores) / sqrt(n_seeds) -- this is the
    advisor-recommended uncertainty for learning curves and corresponds to
    n = number of independent random seeds, NOT n = number of fold scores.
    """
    def _sem(s: pd.Series) -> float:
        n = len(s)
        if n <= 1:
            return 0.0
        return float(s.std(ddof=1) / np.sqrt(n))

    return (
        scores.groupby(["method", "metric", "train_size"])["score"]
        .agg(mean="mean", sem=_sem, n="size")
        .reset_index()
    )


def _rolling_smooth(y: np.ndarray, window: int = 5) -> np.ndarray:
    """Centered rolling mean for cleaner grid plots; preserves endpoints."""
    return pd.Series(y).rolling(window=window, center=True, min_periods=1).mean().to_numpy()


# ---------- learning-curve plotting --------------------------------------------

def _plot_learning_curve_axes(
    ax: plt.Axes,
    curve: pd.DataFrame,
    metric: str,
    *,
    show_legend: bool = True,
    smooth: bool = False,
    smooth_window: int = 5,
) -> None:
    """Plot one metric.

    smooth=False: per-seed mean with shaded ±1 SE band (n = number of seeds).
    smooth=True:  centered rolling mean of the per-seed mean, no band
                  (used in the 2x2 overview grid for visual cleanliness).
    """
    sub = curve[curve["metric"] == metric]
    for method in METHOD_PLOT_ORDER:
        rows = sub[sub["method"] == method].sort_values("train_size")
        if rows.empty:
            continue
        style = STYLE_BY_STRATEGY[METHOD_TO_STRATEGY[method]]
        x = rows["train_size"].to_numpy()
        y = rows["mean"].to_numpy()
        e = rows["sem"].to_numpy()

        if smooth:
            y_plot = _rolling_smooth(y, window=smooth_window)
            ax.plot(
                x,
                y_plot,
                color=style["color"],
                linestyle=style["linestyle"],
                label=f"{style['label']} (smoothed)",
            )
        else:
            ax.fill_between(x, y - e, y + e, color=style["color"], alpha=0.18, linewidth=0)
            ax.plot(
                x,
                y,
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                label=f"{style['label']} (mean ± 1 SE)",
            )

    info = METRIC_DISPLAY[metric]
    ax.set_xlabel("Training-set size (synthetic samples per fold)")
    ax.set_ylabel(info["y_label"])
    ax.set_title(info["title"], pad=8)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.35)
    _apply_clean_axes(ax)
    if show_legend:
        ax.legend(loc="best", frameon=False)


def plot_learning_curve(curve: pd.DataFrame, metric: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(FIG_FULL_WIDTH, FIG_GOLDEN_H), layout="constrained")
    _plot_learning_curve_axes(ax, curve, metric)
    _save_pdf(fig, out_path)


def plot_learning_curve_grid(curve: pd.DataFrame, out_path: Path) -> None:
    # 2x2 grid: smoothed lines (no SD band), independent y-axes per metric.
    fig, axes = plt.subplots(
        2, 2,
        figsize=(FIG_FULL_WIDTH, FIG_FULL_WIDTH * 0.85),
        layout="constrained",
    )
    flat = axes.flatten()
    for ax, metric in zip(flat, METRIC_ORDER):
        _plot_learning_curve_axes(ax, curve, metric, show_legend=False, smooth=True)
    handles, labels = flat[0].get_legend_handles_labels()
    if handles:
        # 'outside lower center' reserves space below the subplots so the
        # legend never overlaps xlabels (matplotlib >= 3.6, requires
        # layout='constrained').
        fig.legend(handles, labels, loc="outside lower center", ncol=len(handles), frameon=False)
    _save_pdf(fig, out_path)


# ---------- p-value plotting ----------------------------------------------------

def _plot_pvalue_axes(
    ax: plt.Axes,
    pv: pd.DataFrame,
    metric: str,
    threshold: float = 0.05,
) -> None:
    sub = pv[pv["metric"] == metric].sort_values("train_size").copy()
    if sub.empty:
        ax.text(0.5, 0.5, f"no data for {metric}", transform=ax.transAxes, ha="center", va="center")
        return

    # When uniform and margin sample the full synthetic pool (e.g. at the
    # learning-curve endpoint), the paired diffs are exactly zero and the
    # t-test is undefined. Treat those points as p = 1 (no detectable
    # difference) so the curve connects cleanly through to the endpoint.
    if "note" in sub.columns:
        sub.loc[sub["note"] == "identical_paired_samples", "p_value"] = 1.0

    sub = sub.dropna(subset=["p_value"])
    x = sub["train_size"].to_numpy()
    p_plot = np.clip(sub["p_value"].to_numpy(dtype=float), 1e-300, 1.0)

    ax.plot(x, p_plot, color="#222222", linestyle="-", marker="o", label="p (uniform vs margin)")
    ax.set_yscale("log")
    ax.axhline(threshold, color="#888888", linestyle="--", linewidth=1.0, label=f"p = {threshold}")

    info = METRIC_DISPLAY[metric]
    ax.set_xlabel("Training-set size (synthetic samples per fold)")
    ax.set_ylabel("p-value (log scale)")
    ax.set_title(info["title"], pad=8)
    ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.35)
    _apply_clean_axes(ax)


def plot_pvalue_curve(pv: pd.DataFrame, metric: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(FIG_FULL_WIDTH, FIG_GOLDEN_H), layout="constrained")
    _plot_pvalue_axes(ax, pv, metric)
    ax.legend(loc="best", frameon=False)
    _save_pdf(fig, out_path)


def plot_pvalue_grid(pv: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(
        2, 2,
        figsize=(FIG_FULL_WIDTH, FIG_FULL_WIDTH * 0.85),
        layout="constrained",
    )
    flat = axes.flatten()
    for ax, metric in zip(flat, METRIC_ORDER):
        _plot_pvalue_axes(ax, pv, metric)
    handles, labels = flat[0].get_legend_handles_labels()
    if handles:
        # 'outside lower center' reserves space for the legend so it never
        # overlaps the bottom subplots' xlabels (matplotlib >= 3.6).
        fig.legend(handles, labels, loc="outside lower center", ncol=len(handles), frameon=False)
    _save_pdf(fig, out_path)


# ---------- main ----------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot learning curves and H2 p-value distributions for the KDD §1.5 revision."
    )
    parser.add_argument(
        "--scores",
        nargs="+",
        type=Path,
        required=True,
        help="Per-method per-seed score CSVs (no_aug, uniform, margin).",
    )
    parser.add_argument(
        "--pvalues-h2",
        type=Path,
        required=True,
        help="H2 p-value CSV from compute_pvalues.py.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results_5May"),
        help="Output directory for PDF figures.",
    )
    parser.add_argument(
        "--no-grid",
        action="store_true",
        help="Skip the optional 2x2 combined grids (4b and 4d).",
    )

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scores = load_scores(args.scores)
    curve = aggregate_curve(scores)
    pv = pd.read_csv(args.pvalues_h2)

    metrics_in_data = [m for m in METRIC_ORDER if m in curve["metric"].unique()]

    saved: List[Path] = []

    # 4a -- learning curves, one per metric
    for metric in metrics_in_data:
        out = args.out_dir / f"learning_curve_{metric}.pdf"
        plot_learning_curve(curve, metric, out)
        saved.append(out)

    # 4b -- learning-curve grid (optional)
    if not args.no_grid and len(metrics_in_data) == 4:
        out = args.out_dir / "learning_curves_grid.pdf"
        plot_learning_curve_grid(curve, out)
        saved.append(out)

    metrics_in_pv = [m for m in METRIC_ORDER if m in pv["metric"].unique()]

    # 4c -- p-value curves, one per metric
    for metric in metrics_in_pv:
        out = args.out_dir / f"pvalues_h2_{metric}.pdf"
        plot_pvalue_curve(pv, metric, out)
        saved.append(out)

    # 4d -- p-value grid (optional)
    if not args.no_grid and len(metrics_in_pv) == 4:
        out = args.out_dir / "pvalues_h2_grid.pdf"
        plot_pvalue_grid(pv, out)
        saved.append(out)

    print("Saved figures:")
    for p in saved:
        print(f"  {p}")


if __name__ == "__main__":
    main()
