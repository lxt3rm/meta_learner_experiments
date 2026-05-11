# Meta-Learner Experiments

Reproduction code for Zhu & Ler, *LLM-Driven Performance-Space Augmentation
for Meta-learning-Based Algorithm Selection* (KDD '26 Undergraduate
Consortium submission). This repository reproduces the figures and tables
in Section 5 of the paper (Analysis of Results), specifically the
ablation table (Table 1), the H1 / H2 paired *t*-tests, and the learning
curves (Figure 3). The shared-fold protocol is described in Section 4
(Experimental Setup).

## Pipeline position

This repository is **stage 3 of 3** in the full reproduction pipeline:

1. [llm_synth_generator](https://github.com/lxt3rm/llm_synth_generator)
   produces the 5x5 and 7x7 grids of synthetic regression datasets.
2. [`create_meta_dataset/`](create_meta_dataset/) (a subfolder of this
   repo) consumes those raw datasets together with the 42 UCI regression
   datasets vendored under `create_meta_dataset/data/`, and computes the
   12 problexity meta-features (`C1`–`T2`) plus the `r2_*` and `meta_*`
   targets. It produces the four CSVs already cached in `results_meta/`.
3. The top-level scripts in `scripts/` here consume those four CSVs and
   run the no-augmentation / uniform / margin evaluation, the paired
   *t*-tests, and the learning-curve / *p*-value figures.

A reviewer with limited time can skip stages 1 and 2 and reproduce the
paper results directly from the cached `results_meta/*.csv` files using
the commands in the *Quickstart* section below.

## Repository layout

```
meta_learner_experiments/
├── README.md                          # this file
├── requirements.txt                   # tested Python dependencies
├── .gitignore                         # python + ML scratch ignores
├── scripts/
│   ├── run_eval.py                    # entry point: per-seed × per-train-size sweep
│   ├── eval_meta.py                   # regression OOF + augmentation core
│   ├── eval_meta_multilabel.py        # multi-label OOF + augmentation core
│   ├── compute_pvalues.py             # H1 + H2 paired t-tests
│   ├── plot_curves_and_pvalues.py     # learning curves + p-value figures
│   └── plot_learning_curve.py         # shared matplotlib style + helpers
├── results_meta/
│   ├── meta_dataset.csv               # real meta-dataset (42 rows)
│   ├── syn_meta_dataset.csv           # combined synthetic set (730 rows; default)
│   ├── syn_meta_dataset_248.csv       # synthetic from the 5x5 grid
│   └── syn_meta_dataset_482.csv       # synthetic from the 7x7 grid
└── create_meta_dataset/               # stage 2 — see its own README
    ├── README.md
    ├── data/                          # 42 UCI regression CSVs
    ├── meta_labels/                   # tuning + TSCV + Friedman/Nemenyi code
    └── scripts/
```

Generated CSVs and PDFs from the reproduction commands land in
`results_5May/`, which is gitignored.

## Environment

- Python 3.13 (tested with 3.13.2). 3.10–3.12 should also work.
- Pure Python, no platform-specific code.
- **Hardware:** the provided experiments ran on a machine with 32 GiB RAM
  and 8 vCPUs, CPU only. All learners are CPU-only scikit-learn pipelines
  (SVR with `TransformedTargetRegressor` for the regression formulation,
  `MultiOutputClassifier(GaussianNB())` for the multi-label formulation,
  see Section 4 of the paper). No GPU required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Datasets

All four CSVs in `results_meta/` share the 23-column schema consumed by
`scripts/eval_meta.py`:

`dataset, C1–C4, L1–L3, S1–S4, T2, meta_{knn,lr,lasso,ridge,elasticnet}, r2_{knn,lr,lasso,ridge,elasticnet}`

- `C1`–`C4`, `L1`–`L3`, `S1`–`S4`, `T2` are the 12 problexity regression
  complexity measures (Section 3.3 of the paper).
- `r2_*` are the continuous regression targets, the pooled
  out-of-fold R² of each candidate base learner on the underlying dataset.
- `meta_*` are the binary multi-label targets, one bit per candidate
  indicating whether it is statistically indistinguishable from the
  top-ranked algorithm under a Friedman + Nemenyi critical-distance test
  at α = 0.05.

### `meta_dataset.csv` (42 rows)

The real meta-dataset, one row per UCI regression dataset.

### Synthetic meta-datasets

- `syn_meta_dataset_248.csv` (248 rows). Built from the 5x5 grid produced
  by [llm_synth_generator](https://github.com/lxt3rm/llm_synth_generator).
- `syn_meta_dataset_482.csv` (482 rows). Built from the 7x7 grid.
- `syn_meta_dataset.csv` (730 rows). The concatenation of the two above
  (248 + 482 = 730). This is the **default** synthetic set used by
  `run_eval.py` and is the file the paper reports.

The synthetic set is only appended to the training fold during evaluation.
Test folds remain real-only, so out-of-fold scores are always measured on
real datasets (Section 4 of the paper).

To rebuild any of these CSVs from scratch, see
[`create_meta_dataset/README.md`](create_meta_dataset/README.md).

## Quickstart (using cached CSVs)

Run all commands from this repo's root. The pipeline has three stages.

### Step 1 — Per-seed evaluation (three runs)

Each run sweeps `train_size ∈ {20, 40, …, 730}` and `seed ∈ {11, 12, …, 20}`,
fits the meta-learner from scratch for every (`train_size`, `seed`) pair
using 10 × 10 repeated K-fold OOF, and records all four metrics per seed
(R², Hamming loss, subset accuracy, partial-label accuracy). Identical
seeds across the three runs produce identical real-row partitions
(`KFold(random_state=seed + r)`), so the downstream paired *t*-tests are
valid by construction.

```bash
# A. No augmentation
python3 scripts/run_eval.py \
  --method no_aug \
  --out results_5May/no_aug_per_seed_scores.csv

# B. Uniform sampling of synthetic instances
python3 scripts/run_eval.py \
  --method uniform \
  --out results_5May/uniform_per_seed_scores.csv

# C. Margin-based sampling of synthetic instances
python3 scripts/run_eval.py \
  --method margin \
  --out results_5May/margin_per_seed_scores.csv
```

Each call writes one CSV with columns `method, metric, train_size, seed,
score`. The fixed-budget ablation table (Table 1 in Section 5 of the
paper) reads the rows where `train_size == 400`.

### Step 2 — Paired *t*-tests

```bash
python3 scripts/compute_pvalues.py \
  --scores results_5May/no_aug_per_seed_scores.csv \
           results_5May/uniform_per_seed_scores.csv \
           results_5May/margin_per_seed_scores.csv \
  --out-h1 results_5May/pvalues_h1.csv \
  --out-h2 results_5May/pvalues_h2.csv
```

- `pvalues_h1.csv`: H1 paired *t*-test at the learning-curve endpoint
  `n_syn = 730`, where uniform and margin collapse to one augmentation
  arm. One row per metric.
- `pvalues_h2.csv`: H2 paired *t*-test of uniform vs margin at every
  `train_size` point on the curve.

Multiple-testing correction is intentionally not applied; see the `TODO`
at the top of `scripts/compute_pvalues.py`.

### Step 3 — Figures

```bash
python3 scripts/plot_curves_and_pvalues.py \
  --scores results_5May/no_aug_per_seed_scores.csv \
           results_5May/uniform_per_seed_scores.csv \
           results_5May/margin_per_seed_scores.csv \
  --pvalues-h2 results_5May/pvalues_h2.csv \
  --out-dir results_5May
```

Produces ten PDFs in `results_5May/`:

- `learning_curve_{r2,hamming,subset_acc,partial_acc}.pdf`: learning
  curves with mean ± 1 SE bands across seeds.
- `learning_curves_grid.pdf`: combined 2 × 2 grid.
- `pvalues_h2_{r2,hamming,subset_acc,partial_acc}.pdf`: *p*-value
  evolution (log y) with the *p* = 0.05 threshold marked.
- `pvalues_h2_grid.pdf`: combined 2 × 2 *p*-value grid.

## Full reproduction (rebuild the cached CSVs)

To regenerate `results_meta/meta_dataset.csv` and the three synthetic
files from raw inputs, see
[`create_meta_dataset/README.md`](create_meta_dataset/README.md). The
short version is:

1. Real meta-dataset (42 rows). Run `combine_meta_pipeline.py --mode both`
   over `create_meta_dataset/data/`, then copy the resulting
   `meta_dataset.csv` into `results_meta/`.
2. Synthetic meta-datasets. Generate the 5x5 and 7x7 pools with
   [llm_synth_generator](https://github.com/lxt3rm/llm_synth_generator),
   then run `combine_meta_pipeline.py --mode both` over each grid's
   accepted datasets to produce `syn_meta_dataset_248.csv` and
   `syn_meta_dataset_482.csv`, then concatenate (with the same column
   order) into `syn_meta_dataset.csv`.

## Configuration

`scripts/run_eval.py` CLI knobs. Defaults match the values reported in the
paper (Section 4 of the paper).

| Flag | Default | Meaning |
| --- | --- | --- |
| `--method` | required | One of `no_aug`, `uniform`, `margin`. |
| `--meta-dataset` | `results_meta/meta_dataset.csv` | Path to the real meta-dataset. |
| `--synthetic-meta-dataset` | `results_meta/syn_meta_dataset.csv` | Path to the synthetic meta-dataset. Loaded but ignored for `no_aug`. |
| `--metrics` | all four | Subset of `r2 hamming subset_acc partial_acc`. |
| `--train-sizes` | `[20, 40, …, N]` (N = synthetic rows; endpoint appended) | Synthetic budget per fold. |
| `--seed`, `--n-seeds`, `--seed-step` | 11, 10, 1 | Default seed sweep is {11, …, 20}. |
| `--seeds` | unset | Comma-separated explicit seeds. Overrides the sweep flags. |
| `--n-splits`, `--n-repeats` | 10, 10 | Repeated K-fold protocol. |
| `--alpha` | 10.0 | Softmax temperature for margin sampling (Section 4 of the paper). |

For a smoke test that only computes R² on two seeds, pass
`--metrics r2 --n-seeds 2`.

## Metrics

`run_eval.py` emits four metric names. Three appear in the paper:

- `r2` (regression formulation). Pooled out-of-fold R², averaged across
  the five `r2_*` targets per repeat then across repeats (Section 4.1 of the paper).
- `hamming` (multi-label, primary). Mean per-label error.
- `subset_acc` (multi-label). Fraction of datasets where all five binary
  labels match.

The fourth metric, `partial_acc`, is auxiliary and is **not** reported in
the paper because it is the complement of Hamming loss (1 − Hamming loss
in expectation across the per-label / per-instance average), so it carries
the same information. It is retained in the script for inspection.
