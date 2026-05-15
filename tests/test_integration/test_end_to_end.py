"""Integration smoke tests for experiment entry points."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "script",
    [
        "experiments/runner.py",
        "experiments/runner_reg.py",
        "experiments/post_prediction.py",
        "experiments/permutation_importance.py",
        "experiments/internal_check.py",
    ],
)
def test_experiment_scripts_expose_help_without_running_jobs(script):
    result = subprocess.run(
        [sys.executable, script, "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in result.stdout.lower()
