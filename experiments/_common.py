"""Shared helpers for experiment entry points.

The goal of this module is modest: keep runner scripts import-safe and make
their configuration explicit without changing the underlying experiment logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rfimputation.utils.missing import remove_mar, remove_mcar, remove_mnar


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_SEED = 42
DEFAULT_RANDOM_STATE_COUNT = 10
DEFAULT_RANDOM_STATE_MAX = 1_000_000
DEFAULT_MISSING_PERCENTAGES = [0.10, 0.30, 0.50, 0.70]
DEFAULT_MISSING_TYPES = ("mcar", "mnar", "mar")


def build_random_states(
    seed: int = DEFAULT_RANDOM_SEED,
    count: int = DEFAULT_RANDOM_STATE_COUNT,
    max_value: int = DEFAULT_RANDOM_STATE_MAX,
) -> list[int]:
    """Return deterministic random states for repeated experiment runs."""
    rng = np.random.RandomState(seed)
    return [int(value) for value in rng.randint(1, max_value, size=count)]


def make_missing_frame(
    frame: pd.DataFrame,
    mechanism: str,
    pct: float,
    random_state: int,
) -> pd.DataFrame:
    """Apply one missingness mechanism to a single frame."""
    if mechanism == "mcar":
        return remove_mcar(frame, pct=pct, random_state=random_state)
    if mechanism == "mnar":
        return remove_mnar(frame, q=0.8, p=pct, random_state=random_state)
    if mechanism == "mar":
        return remove_mar(frame, q=0.8, p=pct, random_state=random_state)
    raise ValueError(f"Unsupported missingness mechanism: {mechanism}")


def make_missing_patterns(
    frame: pd.DataFrame,
    pct: float,
    random_state: int,
    missing_types: list[str] | tuple[str, ...] = DEFAULT_MISSING_TYPES,
) -> dict[str, pd.DataFrame]:
    """Create a missing-data version of ``frame`` for each requested mechanism."""
    return {
        mechanism: make_missing_frame(frame, mechanism, pct=pct, random_state=random_state)
        for mechanism in missing_types
    }


def classification_target(values: Any) -> pd.Series:
    """Encode classification targets to deterministic integer labels."""
    return pd.Series(pd.Categorical(values).codes, name="class")


def regression_target(values: Any) -> pd.Series:
    """Normalize regression targets to a numeric pandas Series."""
    return pd.Series(values, name="target").astype(float)


def ensure_directory(path: Path) -> Path:
    """Create ``path`` and return it for inline use."""
    path.mkdir(parents=True, exist_ok=True)
    return path
