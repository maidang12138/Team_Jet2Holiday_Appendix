# Code map

| Question | Code location |
| --- | --- |
| Where is the raw workbook backed up and imported? | src/data/import_raw.py |
| Which first-pass rules normalize fields? | src/data/clean_data.py |
| Which final rules exclude conflicts and infer facilities? | src/data/clean_v2.py |
| Which predictors are supplied to all baseline algorithms? | SOURCES, feature_columns, and HousingFeatures in src/baselines/experiment_v3.py |
| Where are OLS, Ridge, XGBoost, and LightGBM created? | make_pipeline and CANDIDATES in experiment_v3.py |
| Where are fixed time and neighborhood splits defined? | splits and run in experiment_v3.py |
| How are predictions converted to price units? | Training-residual Duan factors in experiment_v3.py and spatial_trial_v1.py |
| How are regions fitted and unsupported locations handled? | locations and regional in src/spatial/spatial_trial_v1.py |
| Where is the final recency-weighted approach implemented? | fit_policy, policy decay12, in src/temporal/spatial_trial_v2.py |
| How is quarterly replay constructed? | quarter and main in spatial_trial_v2.py |
| Where are physical clusters and district experts compared? | physical, geography, routed, selection in src/neighborhoods/compare.py |
| How are historical prices generated without future sales? | historical_residuals, snapshot, attach_history in src/neighborhoods/premium_trial.py |
| Where is the baseline independently checked? | src/evaluation/verify_experiment.py |
| Which script prepares paired dashboard diagnostics? | src/evaluation/round1_diagnostics.py |
| Which model does the dashboard property form use? | src/dashboard/estimator.py loads the original citywide time LightGBM |

The baseline pipeline keeps all four algorithms in one file to preserve common
preprocessing, splits, and target definitions. The spatial and neighborhood
branches reuse that factory. Comparisons therefore change the intended routing,
weights, or added predictors instead of introducing different feature pipelines.
