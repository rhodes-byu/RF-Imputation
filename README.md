# RF-Imputation

[![CI](https://anonymous.4open.science/r/RF-Imputation-B06D/workflows/CI/badge.svg)](https://anonymous.4open.science/r/RF-Imputation-B06D/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

A comprehensive Python library for missing data imputation research, featuring the novel **RFGAP** (Random Forest with Gap-filling) algorithm alongside traditional imputation methods.

## 🚀 Quick Start

### Installation

#### Install from Anonymous Repository

**Note**: The anonymous repository URL may have limitations for direct pip installation. We recommend using the local installation method below.

**Method 1: Local Installation (Recommended)**
```bash
# Download and extract the repository
# Visit: https://anonymous.4open.science/r/RF-Imputation-B06D
# Download as ZIP or clone if git access is available

# Navigate to the extracted directory
cd RF-Imputation

# Install dependencies and package
pip install -r requirements.txt
pip install -e .
```

**Method 2: Direct Git Installation (if git access works)**
```bash
# Install the latest version
pip install git+https://anonymous.4open.science/r/RF-Imputation-B06D.git

# Install from a specific branch
pip install git+https://anonymous.4open.science/r/RF-Imputation-B06D.git@cleanup

# Install in development mode
pip install -e git+https://anonymous.4open.science/r/RF-Imputation-B06D.git#egg=rfimputation
```

#### Install from PyPI (when available)

```bash
pip install rfimputation
```

#### Troubleshooting Installation

If you encounter issues with the anonymous repository:

1. **Download manually**: Visit the repository URL and download as ZIP
2. **Check dependencies**: Ensure you have Python 3.10+ and required packages
3. **Virtual environment**: Consider using a fresh virtual environment:
   ```bash
   python -m venv rfimputation_env
   source rfimputation_env/bin/activate  # On Windows: rfimputation_env\Scripts\activate
   pip install -r requirements.txt
   pip install -e .
   ```

### Basic Usage

```python
import rfimputation as rfi
import pandas as pd
import numpy as np

# Create sample data with missing values
data = pd.DataFrame({
    'A': [1, 2, np.nan, 4, 5],
    'B': [5, np.nan, 3, 2, 1], 
    'C': [1, 2, 3, np.nan, 5]
})

# Use RFGAP imputation
imputer = rfi.core.RFGAPImputer()
imputed_data = imputer.fit_transform(data)
```

### Command Line Interface

```bash
# Basic imputation
rfimpute data.csv --method rfgap --output imputed_data.csv

# Compare methods
rfimpute data.csv --method mice --verbose
```

## 📦 Package Structure

```
rfimputation/
├── core/                    # Core RFGAP algorithms
│   ├── rfgap.py            # RFGAP algorithm implementation
│   └── rfgapimpute.py      # High-level RFGAP interface
├── methods/                 # Traditional imputation methods
│   ├── mice.py             # Multiple Imputation by Chained Equations
│   ├── missforest.py       # MissForest (Random Forest) imputation
│   ├── knn.py              # K-Nearest Neighbors imputation
│   ├── methods.py          # Statistical imputation methods
│   └── emimpute.py         # Expectation-Maximization imputation
├── utils/                   # Utility functions
│   ├── missing.py          # Missing data generation (MCAR, MAR, MNAR)
│   ├── metrics.py          # Evaluation metrics
│   └── data.py             # Data processing utilities
└── datasets/               # Dataset loading utilities

experiments/                 # Experimental scripts and runners
notebooks/                  # Analysis and tutorial notebooks  
tests/                      # Comprehensive test suite
docs/                       # Documentation
examples/                   # Usage examples
scripts/                    # CLI tools
```

## 🔬 Features

- **🌟 RFGAP Algorithm**: Novel Random Forest-based imputation method
- **📊 Traditional Methods**: MICE, MissForest, K-NN, and statistical imputation
- **🎯 Missing Data Generation**: Tools for creating MCAR, MAR, and MNAR patterns  
- **📈 Evaluation Metrics**: Comprehensive imputation quality assessment
- **⚡ Research Framework**: Complete experimental setup for imputation research
- **🖥️ CLI Interface**: Command-line tools for easy usage
- **📚 Documentation**: Comprehensive guides and API documentation

## 🛠️ Development

### Setup Development Environment

```bash
# Clone repository
git clone https://anonymous.4open.science/r/RF-Imputation-B06D.git
cd RF-Imputation

# Install in development mode
pip install -e .[dev]

# Install pre-commit hooks
pre-commit install
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=rfimputation

# Run specific test category
pytest tests/test_core/
```

### Code Quality

```bash
# Format code
black rfimputation/

# Lint code  
flake8 rfimputation/

# Type checking
mypy rfimputation/
```

## 📚 Documentation

- **[Installation Guide](docs/installation.rst)** - Setup and requirements
- **[Quick Start](docs/quickstart.rst)** - Get started quickly  
- **[API Reference](docs/api/)** - Detailed API documentation
- **[Examples](examples/)** - Usage examples and tutorials
- **[Contributing](CONTRIBUTING.md)** - How to contribute

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details on:

- Development setup
- Code standards  
- Testing guidelines
- Pull request process

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📖 Citation

If you use this software in your research, please cite:

```bibtex
@software{rfimputation2025,
  title={RF-Imputation: A Comprehensive Library for Missing Data Imputation},
  author={Anonymous Research Group},
  year={2025},
  url={https://anonymous.4open.science/r/RF-Imputation-B06D}
}
```

## 🆘 Support

- **Issues**: [GitHub Issues](https://anonymous.4open.science/r/RF-Imputation-B06D/issues)
- **Discussions**: [GitHub Discussions](https://anonymous.4open.science/r/RF-Imputation-B06D/discussions)
- **Documentation**: [Read the Docs](https://rf-imputation.readthedocs.io)

---

**Note**: This package is currently undergoing restructuring. Some features may be temporarily unavailable as we improve the codebase organization and add comprehensive testing.


