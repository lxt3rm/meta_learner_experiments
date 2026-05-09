#!/usr/bin/env python3
"""
Paired t-tests for the two hypotheses driving the §1.3-§1.4 KDD revision.

H1 -- Synthetic-augmentation hypothesis. At the learning-curve endpoint the
uniform and margin sampling strategies sample the full synthetic set and are
therefore equivalent, collapsing to a single "augmentation" condition. So H1
is one paired t-test per metric (4 tests total).

H2 -- Sampling-strategy hypothesis. For every metric × train_size point on
the curve, run a paired t-test of uniform vs margin per-seed scores
(~120 tests total).

Inputs:  three per-method per-seed CSVs from run_eval.py (no_aug, uniform, margin).
Outputs: results_5May/pvalues_h1.csv, results_5May/pvalues_h2.csv.

Multiple-testing correction is intentionally NOT applied here -- see TODO below.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# TODO(post-Thursday): apply Bonferroni / Benjamini-Hochberg if the advisor asks.
# Bonferroni for H2 alone would multiply p_value by len(metrics) * len(train_sizes).
# Benjamini-Hochberg requires sorting all p-values together and applying the BH step.

ALL_METRICS = ["r2", "hamming", "subset_acc", "partial_acc"]
EXPECTED_METHODS = {"no_aug", "uniform", "margin"}
ENDPOINT_TOL = 1e-6


def _paired_diff_ci(diffs: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Return (mean_diff, ci_low, ci_high) for paired-difference Student-t CI."""
    n = len(diffs)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    mean_diff = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return mean_diff, mean_diff - t_crit * se, mean_diff + t_crit * se


def _get_paired(
    df: pd.DataFrame, method_a: str, method_b: str, metric: str, train_size: int
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Return (a_scores, b_scores, common_seeds) aligned by seed."""
    sub = df[(df["metric"] == metric) & (df["train_size"] == train_size)]
    a = sub[sub["method"] == method_a].set_index("seed")["score"]
    b = sub[sub["method"] == method_b].set_index("seed")["score"]
    common = sorted(set(a.index) & set(b.index))
    return (
        np.array([a.loc[s] for s in common], dtype=float),
        np.array([b.loc[s] for s in common], dtype=float),
        common,
    )


def compute_h1(df: pd.DataFrame, alternative: str) -> pd.DataFrame:
    """One paired t-test per metric: augmentation (== uniform at endpoint) vs no_aug."""
    train_sizes = sorted(int(x) for x in df["train_size"].unique())
    endpoint = train_sizes[-1]

    rows = []
    for metric in [m for m in ALL_METRICS if m in df["metric"].unique()]:
        u_scores, n_scores, seeds_un = _get_paired(df, "uniform", "no_aug", metric, endpoint)
        m_scores, _, _ = _get_paired(df, "margin", "no_aug", metric, endpoint)

        # Sanity check: uniform and margin should produce identical scores at endpoint
        # (both sample the full synthetic set without replacement).
        check_passed = True
        if len(u_scores) == len(m_scores) and len(u_scores) > 0:
            max_diff = float(np.abs(u_scores - m_scores).max())
            if max_diff > ENDPOINT_TOL:
                check_passed = False
                print(
                    f"[WARN] H1 endpoint check failed for metric={metric}: "
                    f"max |uniform - margin| = {max_diff:.3e} > {ENDPOINT_TOL:.0e}. "
                    f"This suggests non-determinism in meta-learner training.",
                    file=sys.stderr,
                )
        else:
            check_passed = False
            print(
                f"[WARN] H1 endpoint check skipped for metric={metric}: "
                f"uniform has {len(u_scores)} seeds, margin has {len(m_scores)}.",
                file=sys.stderr,
            )

        if len(u_scores) < 2:
            print(
                f"[WARN] H1 metric={metric}: only {len(u_scores)} paired seeds at endpoint; skipping.",
                file=sys.stderr,
            )
            continue

        result = stats.ttest_rel(u_scores, n_scores, alternative=alternative)
        diffs = u_scores - n_scores
        mean_diff, ci_low, ci_high = _paired_diff_ci(diffs)

        rows.append(
            {
                "metric": metric,
                "endpoint_train_size": int(endpoint),
                "t_stat": float(result.statistic),
                "p_value": float(result.pvalue),
                "n_seeds": int(len(u_scores)),
                "mean_diff": mean_diff,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "endpoint_check_passed": bool(check_passed),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "metric",
            "endpoint_train_size",
            "t_stat",
            "p_value",
            "n_seeds",
            "mean_diff",
            "ci_low",
            "ci_high",
            "endpoint_check_passed",
        ],
    )


def compute_h2(df: pd.DataFrame, alternative: str) -> pd.DataFrame:
    """One paired t-test per (metric, train_size): uniform vs margin.

    Special case: when uniform and margin produce byte-identical scores for
    every seed (e.g. at the learning-curve endpoint where both sample the full
    synthetic set without replacement, and for permutation-invariant
    classifiers like the multi-label Binary-Relevance GaussianNB pipeline),
    the paired t-test is undefined (zero variance in the differences). We
    emit a structured row with NaN statistics and ``note='identical_paired_samples'``
    rather than relying on scipy's silent divide-by-zero NaN, so downstream
    plotting can render this case unambiguously.
    """
    rows = []
    train_sizes = sorted(int(x) for x in df["train_size"].unique())
    metrics = [m for m in ALL_METRICS if m in df["metric"].unique()]

    for metric in metrics:
        for ts in train_sizes:
            u_scores, m_scores, seeds = _get_paired(df, "uniform", "margin", metric, ts)
            if len(u_scores) < 2:
                print(
                    f"[WARN] H2 metric={metric} train_size={ts}: only {len(u_scores)} paired seeds; skipping.",
                    file=sys.stderr,
                )
                continue

            diffs = u_scores - m_scores
            if np.all(diffs == 0):
                rows.append(
                    {
                        "metric": metric,
                        "train_size": int(ts),
                        "t_stat": float("nan"),
                        "p_value": float("nan"),
                        "n_seeds": int(len(u_scores)),
                        "mean_diff": 0.0,
                        "note": "identical_paired_samples",
                    }
                )
                continue

            result = stats.ttest_rel(u_scores, m_scores, alternative=alternative)
            rows.append(
                {
                    "metric": metric,
                    "train_size": int(ts),
                    "t_stat": float(result.statistic),
                    "p_value": float(result.pvalue),
                    "n_seeds": int(len(u_scores)),
                    "mean_diff": float(np.mean(diffs)),
                    "note": "",
                }
            )

    return pd.DataFrame(
        rows,
        columns=["metric", "train_size", "t_stat", "p_value", "n_seeds", "mean_diff", "note"],
    )


def _print_h2_summary(h2: pd.DataFrame) -> None:
    if h2.empty:
        print("(H2 produced no rows)")
        return
    print("H2 summary (uniform vs margin, p < 0.05):")
    for metric in [m for m in ALL_METRICS if m in h2["metric"].unique()]:
        sub = h2[h2["metric"] == metric].sort_values("train_size")
        sig = sub[sub["p_value"] < 0.05]
        n_sig = len(sig)
        if n_sig:
            first = int(sig["train_size"].min())
            print(f"  {metric}: {n_sig}/{len(sub)} points significant; first at train_size={first}")
        else:
            print(f"  {metric}: 0/{len(sub)} points significant")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired t-tests for H1 (augmentation vs no_aug at endpoint) and H2 (uniform vs margin per-point)."
    )
    parser.add_argument(
        "--scores",
        nargs="+",
        type=Path,
        required=True,
        help="Paths to per-method *_per_seed_scores.csv files (no_aug, uniform, margin).",
    )
    parser.add_argument(
        "--out-h1",
        type=Path,
        default=Path("results_5May/pvalues_h1.csv"),
        help="Output CSV for H1 (4 rows, one per metric).",
    )
    parser.add_argument(
        "--out-h2",
        type=Path,
        default=Path("results_5May/pvalues_h2.csv"),
        help="Output CSV for H2 (one row per metric × train_size).",
    )
    parser.add_argument(
        "--alternative",
        choices=["two-sided", "greater", "less"],
        default="two-sided",
        help="Alternative hypothesis for ttest_rel.",
    )

    args = parser.parse_args()

    dfs = [pd.read_csv(p) for p in args.scores]
    df = pd.concat(dfs, ignore_index=True)

    methods = set(df["method"].unique())
    missing = EXPECTED_METHODS - methods
    if missing:
        print(
            f"[ERROR] Missing methods in concatenated scores: {sorted(missing)}. "
            f"Got: {sorted(methods)}.",
            file=sys.stderr,
        )
        sys.exit(1)

    h1 = compute_h1(df, args.alternative)
    h2 = compute_h2(df, args.alternative)

    args.out_h1.parent.mkdir(parents=True, exist_ok=True)
    args.out_h2.parent.mkdir(parents=True, exist_ok=True)
    h1.to_csv(args.out_h1, index=False)
    h2.to_csv(args.out_h2, index=False)

    print(f"Wrote H1 ({len(h1)} rows) → {args.out_h1}")
    print(f"Wrote H2 ({len(h2)} rows) → {args.out_h2}")
    print()
    if not h1.empty:
        print("H1 (augmentation vs no_aug, paired across seeds at endpoint):")
        print(h1.to_string(index=False))
        print()
    _print_h2_summary(h2)


if __name__ == "__main__":
    main()
