"""Integration smoke tests for the package surface."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_package_imports_in_a_clean_python_process():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import rfimputation; "
                "from rfimputation.datasets import load_class_data, load_reg_data; "
                "print(rfimputation.__version__)"
            ),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "0.1.0"
