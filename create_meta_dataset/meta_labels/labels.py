from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range


@dataclass(frozen=True)
class MetaLabelSummary:
    """
    Statistical summary used to derive multi-label meta-labels from fold-level
    performance across algorithms.

    Attributes
    ----------
    meta_labels:
        dict[algo_name, 0/1]
        1 means the algorithm is statistically indistinguishable from the best
        under the Friedman + Nemenyi-style CD rule.
    avg_ranks:
        dict[algo_name, float]
        Lower rank is better because ranks are assigned with descending performance.
    friedman_stat:
        Friedman test statistic.
    friedman_p_value:
        p-value from the Friedman test.
    critical_distance:
        Nemenyi critical distance. None when not needed / not defined.
    significant:
        True if Friedman rejects the null at the chosen alpha.
    alpha:
        Significance level used.
    """
    meta_labels: dict[str, int]
    avg_ranks: dict[str, float]
    friedman_stat: float
    friedman_p_value: float
    critical_distance: float | None
    significant: bool
    alpha: float


def _nemenyi_critical_distance(num_algorithms: int, num_blocks: int, alpha: float = 0.05) -> float:
    """
    Compute the Nemenyi critical distance.

    CD = q_alpha * sqrt(k(k+1)/(6N))

    where q_alpha is based on the Studentized range statistic.
    """
    if num_algorithms < 2:
        raise ValueError("num_algorithms must be >= 2")
    if num_blocks < 1:
        raise ValueError("num_blocks must be >= 1")

    # For Nemenyi, q_alpha is the Studentized range critical value divided by sqrt(2)
    q_alpha = float(studentized_range.ppf(1 - alpha, num_algorithms, np.inf) / math.sqrt(2.0))
    cd = q_alpha * math.sqrt(num_algorithms * (num_algorithms + 1) / (6.0 * num_blocks))
    return float(cd)


def compute_multilabel_summary(
    perf_df: pd.DataFrame,
    alpha: float = 0.05,
    higher_is_better: bool = True,
) -> MetaLabelSummary:
    """
    Compute multi-label meta-labels from a fold-level performance matrix.

    Parameters
    ----------
    perf_df:
        DataFrame of shape (n_folds, n_algorithms),
        where each column is an algorithm and each row is one CV split result.
    alpha:
        Significance level.
    higher_is_better:
        True for R^2, accuracy, etc.

    Returns
    -------
    MetaLabelSummary
    """
    if perf_df.shape[1] < 3:
        raise ValueError(
            "Friedman-based multi-label generation requires at least 3 algorithms. "
            f"Got {perf_df.shape[1]}."
        )

    if perf_df.isnull().any().any():
        raise ValueError("perf_df contains NaNs; cannot compute statistical meta-labels.")

    num_blocks, num_algorithms = perf_df.shape

    # Rank each row: rank 1 = best
    ranks = perf_df.rank(axis=1, ascending=not higher_is_better, method="average")
    avg_ranks_series = ranks.mean(axis=0)
    avg_ranks = {k: float(v) for k, v in avg_ranks_series.to_dict().items()}

    # Friedman test across algorithm columns
    arrays = [perf_df[col].to_numpy(dtype=float) for col in perf_df.columns]
    friedman_stat, friedman_p_value = friedmanchisquare(*arrays)

    # Handle degenerate numeric cases safely
    if np.isnan(friedman_p_value):
        return MetaLabelSummary(
            meta_labels={col: 1 for col in perf_df.columns},
            avg_ranks=avg_ranks,
            friedman_stat=float("nan"),
            friedman_p_value=float("nan"),
            critical_distance=None,
            significant=False,
            alpha=alpha,
        )

    significant = bool(friedman_p_value <= alpha)

    if not significant:
        meta_labels = {col: 1 for col in perf_df.columns}
        cd = None
    else:
        cd = _nemenyi_critical_distance(
            num_algorithms=num_algorithms,
            num_blocks=num_blocks,
            alpha=alpha,
        )
        best_rank = float(avg_ranks_series.min())
        meta_labels = {
            col: int(float(avg_ranks_series[col]) <= best_rank + cd)
            for col in perf_df.columns
        }

    return MetaLabelSummary(
        meta_labels=meta_labels,
        avg_ranks=avg_ranks,
        friedman_stat=float(friedman_stat),
        friedman_p_value=float(friedman_p_value),
        critical_distance=cd,
        significant=significant,
        alpha=alpha,
    )