# RF-Imputation

Research code for missing-data imputation experiments centered on the RF-GAP method, plus baseline imputers, OpenML benchmark loading, and result-compilation scripts used for the ICMLA 2026 paper workflow.

## Repository purpose

This repository contains three main layers:

- `rfimputation/`: package code for RF-GAP, baseline imputers, dataset loading, missingness generation, and metric utilities.
- `experiments/`: long-running experiment entry points that write raw result pickles.
- `scripts/`: aggregation, audit, benchmarking, and paper-support utilities that turn raw pickles into CSV summaries.

The repository includes local CSV benchmark snapshots under `rfimputation/datasets/`, but the active experiment loaders use OpenML and cache processed datasets under `.cache/rfimputation/datasets/` by default.

## Environment setup

The package metadata targets Python 3.10+.

```bash
git clone <repo-url>
cd RF-Imputation-Code
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements.txt
```

If you only want runtime dependencies, `pip install -e .` is sufficient. `requirements.txt` adds the plotting and test tools used by the experiment and validation workflow.

## Data expectations

No manual data download is required for the default experiment path.

- Classification benchmarks come from the OpenML-CC18 suite filtered in [rfimputation/datasets/loaders.py](rfimputation/datasets/loaders.py).
- Regression benchmarks come from OpenML suite `353` with the same filtering style.
- Processed datasets are cached locally in `.cache/rfimputation/datasets/`.
- To override the cache location, set `RFIMPUTATION_DATA_CACHE_DIR=.cache/rfimputation/datasets`.

The checked-in CSV files under `rfimputation/datasets/classification/` and `rfimputation/datasets/regression/` are useful for audit and inventory work, but the current loaders do not read them directly during experiment runs.

## Install and smoke-test

```bash
pytest
python experiments/runner.py --help
python experiments/runner_reg.py --help
python experiments/post_prediction.py --help
python experiments/permutation_importance.py --help
python experiments/internal_check.py --help
```

## Experiments

All experiment scripts are safe to import and expose CLI flags for smaller smoke runs.

### Direct imputation evaluation

Classification:

```bash
python experiments/runner.py \
  --max-datasets 1 \
  --random-state-count 1 \
  --pcts 0.1 \
  --missing-types mcar \
  --n-jobs 1
```

Regression:

```bash
python experiments/runner_reg.py \
  --max-datasets 1 \
  --random-state-count 1 \
  --pcts 0.1 \
  --missing-types mcar \
  --n-jobs 1
```

Expected outputs:

- `results/imputation/classification/*.pkl`
- `results/imputation/regression/*.pkl`
- `results/logs/runner_class_errors.txt` or `results/logs/runner_reg_errors.txt` if failures occur

### Downstream post-prediction evaluation

```bash
python experiments/post_prediction.py \
  --task both \
  --max-datasets 1 \
  --random-state-count 1 \
  --pcts 0.1 \
  --missing-types mcar \
  --n-jobs 1
```

Expected outputs:

- `results/post_prediction/classification/*.pkl`
- `results/post_prediction/regression/*.pkl`

### Permutation-importance experiment

```bash
python experiments/permutation_importance.py \
  --task classification \
  --max-datasets 1 \
  --random-state-count 1 \
  --pcts 0.1 \
  --missing-types mcar \
  --n-jobs 1
```

Expected outputs:

- `results/permutation_importance/classification/*.pkl`

### Internal-check analysis

```bash
python experiments/internal_check.py \
  --max-datasets 1 \
  --mechanisms mcar \
  --pct 0.5 \
  --n-iters 10 \
  --n-jobs 1
```

Expected outputs:

- `results/internal_checks/scores/*.csv`
- `results/internal_checks/figures/*.pdf`

## Compile and summarize results

### Direct imputation summaries

```bash
python scripts/compile_imputation_results.py --task classification
python scripts/compile_imputation_results.py --task regression
```

Outputs:

- `compiled_results/classification_imputation_flat.csv`
- `compiled_results/classification_imputation_rank_summary.csv`
- regression equivalents

Add `--ranking-detail` to also write the per-metric ranking CSV. Add `--collapse-rfgap` if you want notebook-style collapsed RF-GAP summary rows.

### Downstream prediction summaries

```bash
python scripts/compile_post_prediction_results.py --task classification
python scripts/compile_post_prediction_results.py --task regression
```

Outputs:

- `compiled_results/classification_post_prediction_flat.csv`
- `compiled_results/classification_post_prediction_imputed_test_summary.csv`
- `compiled_results/classification_post_prediction_full_test_summary.csv`
- regression equivalents

### Permutation summaries

```bash
python scripts/compile_permutation_results.py --task classification
```

Outputs:

- `compiled_results/classification_permutation_flat.csv`
- `compiled_results/classification_permutation_rank_summary.csv`

### Runtime benchmark

```bash
python scripts/runtime_benchmark.py \
  --task classification \
  --max-datasets 1 \
  --methods rfgap_knn knn_unsupervised mice_unsupervised \
  --pct 0.1 \
  --random-state 42
```

Output:

- `compiled_results/runtime_benchmark.csv`

### Missingness-aware baselines

```bash
python scripts/missingness_aware_baselines.py \
  --task classification \
  --max-datasets 1 \
  --pcts 0.1 \
  --missing-types mcar \
  --random-states 42
```

Output:

- `results/missingness_aware_baselines/classification/*.pkl`

### Statistical testing

```bash
python scripts/statistical_testing.py \
  --input compiled_results/classification_post_prediction_flat.csv \
  --score-col score_imp \
  --reference-method rfgap_knn
```

Output:

- `compiled_results/paired_tests.csv`

## Audit and provenance helpers

These commands inspect the related paper repository without rewriting paper artifacts:

```bash
python scripts/audit_provenance.py
python scripts/check_paper_tables.py
python scripts/benchmark_inventory.py
```

Outputs:

- `results_manifest.csv`
- `paper_artifact_check.csv`
- `benchmark_inventory.csv`

## Project structure notes

- `methods/` is retained as a legacy top-level mirror for older notebooks and scripts. The maintained experiment path imports from `rfimputation/methods/`.
- MissForest remains environment-sensitive because it depends on `missingpy` and scikit-learn compatibility.
- Several large result directories are intentionally gitignored. Regenerate them with the commands above rather than expecting them in a fresh checkout.

## Related workflow documents

- [WORKFLOW.md](WORKFLOW.md)
- [RESULTS_MAP.md](RESULTS_MAP.md)
