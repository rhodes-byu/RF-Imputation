# RF-Imputation

datasets - folder containing two subfolders, one with datasets used for classification tasks and one with datasets used for regression tasks

test_results - folder with all of the results tables from the direct evaluation of imputation on the test sets of the classification datasets

test_results_reg - folder with all of the results tables from the direct evaluation of imputation on the test sets of the regression datasets

train_results - folder with all of the results tables from the direct evaluation of imputation on the train sets of the classification datasets

train_results_reg - folder with all of the results tables from the direct evaluation of imputation on the train sets of the regression datasets

class_permutation_plots.pdf - plots for each classification dataset that show the avg error values of a subset of important and unimportant variables (where importance is determined by the permutation_importance function from sklearn)