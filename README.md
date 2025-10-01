# RF-Imputation

A comprehensive repository for missing data imputation research, featuring the RFGAP (Random Forest with Gap-filling) algorithm and comparison with traditional imputation methods.

## Overview

This repository implements and evaluates various missing data imputation methods, with a focus on the novel RFGAP algorithm. It provides tools for generating different types of missingness patterns (MCAR, MAR, MNAR), performing imputation, and evaluating performance across both classification and regression tasks.

## Repository Structure

### Core Imputation Methods
- **`rfgap.py`** - Core RFGAP algorithm implementation with RFGAP and RFGAPImputer classes
- **`rfgapimpute.py`** - High-level interface for RFGAP imputation
- **`emimpute.py`** - Expectation-Maximization (EM) algorithm imputation
- **`kmeansimpute.py`** - K-Means clustering-based imputation

### Traditional Methods (methods/ directory)
- **`methods.py`** - Baseline imputation methods (median, mean)
- **`mice.py`** - Multiple Imputation by Chained Equations
- **`missforest.py`** - MissForest (Random Forest) imputation
- **`knn.py`** - K-Nearest Neighbors imputation
- **`statimp.py`** - Statistical imputation methods

### Data Processing
- **`makemissing.py`** - Generate missing data patterns (MCAR, MAR, MNAR)
- **`missingmetrics.py`** - Evaluation metrics for missing data imputation
- **`utils.py`** - Utility functions for data handling

### Experimental Scripts
- **`runner.py`** - Main experiment runner for classification datasets
- **`runner_reg.py`** - Main experiment runner for regression datasets
- **`permutation_importance.py`** - Feature importance analysis using permutation
- **`prediction_class.py`** - Predictive performance evaluation for classification
- **`prediction_reg.py`** - Predictive performance evaluation for regression
- **`post_prediction.py`** - Post-hoc analysis of predictions

### Analysis Notebooks (notebooks/ directory)
- **`perm_importance_analysis.ipynb`** - Analysis of feature importance differences
- **`predictive_performance_analysis.ipynb`** - Comprehensive performance analysis
- **`compile_perm.ipynb`** - Compile permutation importance results
- **`compile_post.ipynb`** - Compile post-prediction analysis

### Data and Results
- **`datasets/`** - Classification and regression datasets
- **`results/`** - Experimental results and performance metrics
- **`imputation_results/`** - Stored imputation results for classification
- **`imputation_results_reg/`** - Stored imputation results for regression
- **`test_results/`** - Direct evaluation results on test sets
- **`train_results/`** - Direct evaluation results on training sets
- **`perm_results/`** - Permutation importance analysis results

## Key Functions

### Data Generation
- `remove_mcar()` - Generate Missing Completely at Random patterns
- `remove_mar()` - Generate Missing at Random patterns  
- `remove_mnar()` - Generate Missing Not at Random patterns

### Imputation Methods
- `rfgap_impute()` - RFGAP algorithm imputation
- `kmeans_impute()` - K-means clustering imputation
- `impute_em()` - EM algorithm imputation
- `run_mice()`, `run_missforest()`, `run_knn()` - Traditional method wrappers

### Evaluation
- `instance_metrics()` - Instance-level imputation quality metrics
- `feature_metrics()` - Feature-level imputation quality metrics  
- `joint_metrics()` - Joint distribution preservation metrics

## Usage

1. **Install dependencies**: `pip install -r requirements.txt`
2. **Run experiments**: Execute `runner.py` (classification) or `runner_reg.py` (regression)
3. **Analyze results**: Use notebooks in the `notebooks/` directory for comprehensive analysis

