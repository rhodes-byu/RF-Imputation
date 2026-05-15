# RF-Imputation

`rfimputation` is a Python package for missing-data imputation centered on the RF-GAP method, with baseline imputers, missingness generators, metric utilities, and OpenML dataset loaders.

## Install

The package targets Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

To install test dependencies as well:

```bash
python -m pip install -e ".[test]"
```

## Quick start

```python
import pandas as pd

from rfimputation import rfgap_impute
from rfimputation.utils.missing import remove_mcar

X = pd.DataFrame(
    {
        "x1": [1.0, 2.0, 3.0, 4.0],
        "x2": [0.1, 0.2, 0.3, 0.4],
    }
)
y = pd.Series([0, 1, 0, 1])

X_missing = remove_mcar(X, pct=0.25, random_state=42)
X_imputed = rfgap_impute(X_missing, y, random_state=42, n_iters=1)
```

## OpenML dataset loaders

The package includes OpenML-backed dataset loaders in [rfimputation/datasets/loaders.py](rfimputation/datasets/loaders.py).

- Classification benchmarks come from the OpenML-CC18 suite.
- Regression benchmarks come from OpenML suite `353`.
- Processed datasets are cached under `.cache/rfimputation/datasets/` by default.
- Set `RFIMPUTATION_DATA_CACHE_DIR` to override the cache location.

## Tests

```bash
pytest
```

## Package layout

- `rfimputation/`: installable package code.
- `tests/`: repository test suite.
