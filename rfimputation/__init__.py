"""
RF-Imputation: A comprehensive library for missing data imputation.

This package provides implementations of various imputation methods including
the novel RFGAP (Random Forest Gap-filling) algorithm, along with traditional
methods like MICE, MissForest, and K-NN imputation.

Modules:
    core: Core imputation algorithms including RFGAP
    methods: Traditional imputation methods
    utils: Utility functions for data processing and evaluation
    datasets: Dataset loading and preprocessing utilities
"""

__version__ = "0.1.0"
__author__ = "Jake S Rhodes"
__email__ = "rhodes@stat.byu.edu"

# For now, keep imports simple during restructuring
# Individual modules can be imported as needed:
from rfimputation.core.rfgap import RFGAP
from rfimputation.utils import missing, metrics
from rfimputation.methods import mice
from rfimputation.core.rfgapimpute import rfgap_impute

__all__ = [
    "__version__",
    "__author__", 
    "__email__",
]



from .core.rfgapimpute import rfgap_impute

# Re-export core RFGAP class so users can access it from the top-level package
try:
    from .core.rfgap import RFGAP
except Exception:
    # Import errors should not break package import; RFGAP will be available when core is importable
    RFGAP = None

# Add the exported symbols to __all__ so `from rfimputation import *` includes them
__all__.extend(["rfgap_impute", "RFGAP"])