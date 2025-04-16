# RF-Imputation

datasets - folder containing two subfolders, one with datasets used for classification tasks and one with datasets used for regression tasks

test_results - folder with all of the results tables from the direct evaluation of imputation on the test sets of the classification datasets

test_results_reg - folder with all of the results tables from the direct evaluation of imputation on the test sets of the regression datasets

train_results - folder with all of the results tables from the direct evaluation of imputation on the train sets of the classification datasets

train_results_reg - folder with all of the results tables from the direct evaluation of imputation on the train sets of the regression datasets

class_permutation_plots.pdf - plots for each classification dataset that show the avg error values of a subset of important and unimportant variables (where importance is determined by the permutation_importance function from sklearn)

emimpute.py - script to perform imputation using the EM algorithm

evaluation_class.ipynb - notebook to create direct evaluation tables for classification data

evaluation_class.py - script to obtain direct evaluation metrics for classification data

evaluation_reg.ipynb - notebook to create direct evaluation tables for regression data

evaluation_reg.py - script to obtain direct evaluation metrics for regression data

kmeansimpute.py - script to perform imputation using the K-Means method

makemissing.py - script that preprocesses the data by performing transformations and introducing missing values under some mechanism of missingness

methods.py - script to perform imputation using the median, missforest, mice, or knn methods

missingmetrics.py - script that defines functions for obtaining instance-, feature-, and joint-level metrics

perm_importance_analysis.ipynb - notebook to analyze the differences in imputation performance across imputation methods based on variable importance

perm_importance_class.py - script to obtain feature importance metrics for classification data

perm_importance_reg.py - script to obtain feature importance metrics for regression data

prediction_class.py - script to obtain predictive performance metrics for classification data

prediction_reg.py - script to obtain predictive performance metrics for regression data

predictive_performance_analysis.ipynb - notebook to create predictive performance tables for classification and regression data

predictive_performance_metrics_class.csv - csv file of prediction metrics for classification data

predictive_performance_metrics_reg.csv - csv file of prediction metrics for regression data

preprocessing.py - script that preprocesses the data by performing transformations, doing a train-test split, and introducing missing values under some mechanism of missingness

requirements.txt - file with a list of library dependencies

rfgap.py - script that defines the RFGAP and RFGAPImputer classes

rfgap_impute_example.ipynb - notebook with an example of how to perform RFGAP imputation

rfgapimpute.py - script to perform imputation using the RFGAP method

