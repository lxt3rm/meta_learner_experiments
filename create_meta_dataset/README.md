# create_meta_dataset

Meta-feature and meta-label construction for Zhu & Ler,
*LLM-Driven Performance-Space Augmentation for Meta-learning-Based
Algorithm Selection* (KDD '26 Undergraduate Consortium submission).

This folder implements Section 3.3 of the paper (Meta-Dataset Generation): the
12 problexity regression complexity measures, the per-algorithm pooled
out-of-fold R² (continuous meta-label), and the Friedman + Nemenyi
critical-distance binary multi-label.

## Pipeline position

This is **stage 2 of 3**. Inputs are folders of regression CSVs whose
**last column is the regression target `y`** and earlier columns are
numeric features. Output is one `meta_dataset.csv` whose 23-column schema
matches what `meta_learner_experiments/scripts/eval_meta.py` consumes
verbatim (`dataset, C1–T2, meta_*, r2_*`).

The same script is run twice in the full pipeline:

1. **Real meta-dataset.** Over the 42 UCI regression CSVs in `data/`,
   produces `meta_dataset.csv` for the parent repo's `results_meta/`.
2. **Synthetic meta-datasets.** Over each grid's accepted datasets
   produced by
   [llm_synth_generator](https://github.com/lxt3rm/llm_synth_generator),
   produces `syn_meta_dataset_{248,482}.csv` (which the parent repo then
   concatenates into `syn_meta_dataset.csv`).

## Repository structure

```
create_meta_dataset/
├── README.md                          # this file
├── requirements.txt                   # tested Python dependencies
├── dataset_names.txt                  # smoke-test stub (2 datasets)
├── data/                              # 42 UCI regression CSVs (last column = y)
├── meta_labels/                       # core module
│   ├── cv.py                          # totally-stratified CV splitter (Section 3.3 of the paper)
│   ├── dataset_io.py                  # CSV / NPZ loaders
│   ├── eval.py                        # scaled estimator + R² on splits
│   ├── experiment.py                  # tune-then-evaluate driver per dataset
│   ├── labels.py                      # Friedman + Nemenyi multi-label summary
│   ├── models.py                      # candidate algorithm registry (KNN, LR, Lasso, Ridge, ElasticNet)
│   └── tune.py                        # Optuna TPE inner-CV tuning
└── scripts/
    ├── combine_meta_pipeline.py       # entry point: features + labels + merge
    ├── compute_meta_features.py       # problexity meta-feature computation
    ├── make_dataset_names.py          # rebuild dataset_names.txt from a folder
    └── run_batch.py                   # legacy labels-only entry point
```

## Environment

- Python ≥ 3.11.
- **Hardware:** the provided experiments ran on a machine with 32 GiB RAM
  and 8 vCPUs, CPU only. No GPU required. Wall-clock is dominated by the
  Optuna TPE search and the 10 × 10 outer-fold TSCV per algorithm per
  dataset.

```bash
cd create_meta_dataset
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the real meta-dataset (42 rows)

The 42 UCI regression CSVs are vendored in `data/`. The shipped
`dataset_names.txt` is a 2-entry smoke-test stub. To process all 42,
**omit `--list-file`**; `combine_meta_pipeline.py` then globs `data/*.csv`.

```bash
cd create_meta_dataset
python -m scripts.combine_meta_pipeline \
  --mode both \
  --data-dir data \
  --out-dir results_meta \
  --continue-on-error
```

Outputs in `results_meta/`:

| File | Contents |
| --- | --- |
| `meta_features.csv` | 13 columns: `dataset, C1, C2, C3, C4, L1, L2, L3, S1, S2, S3, S4, T2`. |
| `meta_labels.csv` | 11 columns: `dataset, meta_*` (5), `r2_*` (5). |
| `meta_labels_full.csv` | `meta_labels.csv` plus `rank_*`, Friedman stat / p-value, critical distance, significance flag, time taken. |
| `meta_dataset.csv` | Inner-merge of `meta_features.csv` and `meta_labels.csv` on `dataset`. **This file is what the parent repo expects at `results_meta/meta_dataset.csv`.** |
| `logs/merge_report.json` | Row counts and any feature-only / label-only datasets. |

To install the file in the parent repo, copy it:

```bash
cp results_meta/meta_dataset.csv ../results_meta/meta_dataset.csv
```

## Reproducing the synthetic meta-datasets

Generate the 5x5 and 7x7 synthetic pools first using
[llm_synth_generator](https://github.com/lxt3rm/llm_synth_generator). Each
accepted dataset is written as a CSV with columns `x1, …, xd, y` in
`<llm_synth_generator>/data/accepted/<cell_id>/<dataset_id>/`. To build
the synthetic meta-datasets, flatten all accepted CSVs from one grid into
a single folder, then point `combine_meta_pipeline.py` at it.

```bash
# Example layout after flattening; adjust paths to your environment.
# /tmp/syn_5x5/*.csv   <- all accepted CSVs from the 5x5 grid
# /tmp/syn_7x7/*.csv   <- all accepted CSVs from the 7x7 grid

# 5x5 grid (~248 datasets)
python -m scripts.combine_meta_pipeline \
  --mode both \
  --data-dir /tmp/syn_5x5 \
  --out-dir results_meta_5x5 \
  --continue-on-error
mv results_meta_5x5/meta_dataset.csv ../results_meta/syn_meta_dataset_248.csv

# 7x7 grid (~482 datasets)
python -m scripts.combine_meta_pipeline \
  --mode both \
  --data-dir /tmp/syn_7x7 \
  --out-dir results_meta_7x7 \
  --continue-on-error
mv results_meta_7x7/meta_dataset.csv ../results_meta/syn_meta_dataset_482.csv

# Combined pool (730 rows = 248 + 482), concatenated row-wise, header kept once.
(head -n 1 ../results_meta/syn_meta_dataset_248.csv && \
 tail -n +2 ../results_meta/syn_meta_dataset_248.csv && \
 tail -n +2 ../results_meta/syn_meta_dataset_482.csv) \
 > ../results_meta/syn_meta_dataset.csv
```

The exact row counts (248 / 482) depend on the per-cell acceptance budget
of `llm_synth_generator`; cells in unreachable regions of the performance
space may yield fewer than `w = 10` witnesses.

## Configuration

`scripts/combine_meta_pipeline.py` CLI knobs. Defaults match the protocol
in Section 3.3 of the paper.

| Flag | Default | Effect |
| --- | --- | --- |
| `--mode` | required | `labels`, `features`, or `both`. Use `both` to produce `meta_dataset.csv`. |
| `--data-dir` | `data` | Directory of regression CSVs. Last column must be `y`. |
| `--list-file` | unset | Optional text file with one dataset filename per line. **Omit to glob `<data-dir>/*.csv`** (the canonical path for the full 42-dataset reproduction). |
| `--out-dir` | `results_meta` | Where outputs and `logs/` land. |
| `--npz` | off | If set, loads `.npz` files (`X`, `y` keys) instead of CSV. |
| `--continue-on-error` | off | Log per-dataset failures to `logs/*.errors.csv` instead of raising. |
| `--algos` | `knn lr lasso ridge elasticnet` | Candidate base learners (Section 3.3 of the paper). Friedman-based multi-labelling requires ≥ 3. |
| `--outer-k`, `--outer-repeats` | 10, 10 | Outer TSCV protocol used for evaluation (Section 3.3 of the paper). |
| `--inner-k`, `--inner-repeats` | 10, 1 | Inner TSCV protocol used by Optuna tuning. |
| `--n-trials` | 100 | Optuna TPE trials per tunable algorithm. |
| `--timeout` | 600 | Optuna study timeout in seconds per tunable algorithm. |
| `--seed` | 11 | Global random seed. |
| `--alpha` | 0.05 | Significance level for the Friedman + Nemenyi critical-distance test. |
| `--save-label-artifacts` | off | Additionally save per-dataset `perf`, `params`, `ranks`, `stats` files under `label_artifacts/`. |

The seed and CV protocol are also exposed by `scripts/run_batch.py`, a
legacy labels-only entry point retained for parity.

## Cross-references

- Parent repo (stage 3, evaluation): [`../README.md`](../README.md).
- Sibling repo (stage 1, synthetic dataset generation):
  [llm_synth_generator](https://github.com/lxt3rm/llm_synth_generator).
