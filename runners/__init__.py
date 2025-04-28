from .rfgap_vars import (rfgap_mean, rfgap_mean_global,
                        rfgap_median, rfgap_median_global,
                        rfgap_knn, rfgap_knn_global)

from .mice import (mice_unsupervised, mice_class_cond, mice_y_feat)
from .missforest import (missforest_unsupervised, missforest_class_cond, missforest_y_feat)
from .knn import (knn_unsupervised, knn_class_cond, knn_y_feat)
from .statimp import (mean_impute, mean_impute_global, median_impute, median_impute_global)
from .kmeans import (kmeans_unsupervised, kmeans_class_cond, kmeans_y_feat)

supervised = [rfgap_mean, rfgap_mean_global, rfgap_median,
              rfgap_median_global, rfgap_knn, rfgap_knn_global,
              mice_class_cond, mice_y_feat,
              missforest_class_cond, missforest_y_feat,
              knn_class_cond, knn_y_feat, mean_impute, median_impute,
              kmeans_class_cond, kmeans_y_feat]

unsupervised = [mice_unsupervised, missforest_unsupervised,
                knn_unsupervised, mean_impute_global, 
                median_impute_global, kmeans_unsupervised]


regression_methods = [rfgap_mean_global,
                        rfgap_median_global, rfgap_knn_global,
                        mice_unsupervised, missforest_unsupervised,
                        knn_unsupervised, mean_impute_global,
                        median_impute_global, kmeans_unsupervised]




all_methods = supervised + unsupervised