# Suzhou Resale Housing Price Prediction

This source submission covers transaction cleaning, regression baselines,
spatial and temporal optimization, neighborhood comparisons, and the local dashboard.
All monetary errors below are in CNY 10,000.

The selected fixed model is **four-zone LightGBM with a 12-month training-weight
half-life**. Its historical test MAE is 25.5201. The historical price-tier ensemble
achieved lower MAE, 24.4868, and remains an extension. The selected approach trades
this average-error advantage for slightly lower RMSE, smaller mean underprediction
of expensive homes, and fewer model branches.

## Start here

1. Create a Python 3.14 virtual environment.
2. Install requirements.txt using python -m pip install -r requirements.txt.
3. Run python run.py check.
4. Read docs/RUNNING.md to stage data and execute experiments.

## Source organization

| Folder | Responsibility |
| --- | --- |
| src/data/ | Raw Excel import, initial cleaning, final rules and audits |
| src/baselines/ | Shared OLS, Ridge, XGBoost, LightGBM pipelines, splits, tuning, SHAP |
| src/spatial/ | Four/five-zone experts, fallback, neighboring-expert comparisons |
| src/temporal/ | Recency weights, training windows, calibration, blending, quarterly replay |
| src/neighborhoods/ | Physical profiles, administrative routing, historical prices |
| src/price_ranges/ | Conditional price-band LightGBM experiments |
| src/evaluation/ | Independent baseline verification, paired diagnostics, figure audits |
| src/inference/ | Saved baseline inference and the property catalog |
| src/dashboard/ | HTTP server, charts, map, property-entry UI and API checks |
| vendor/scipilot/ | Attributed profiling and figure-audit utilities |
| docs/ | English data, model, and execution explanations |
| results/ | Original compact numeric summaries and validation choices |
| config/ | Provenance and file integrity inventory |

The four baseline algorithms share experiment_v3.py so they use identical splits
and preprocessing. Its model factory and configuration grid distinguish models.
Legacy Python module names remain available because saved joblib files reference
them. run.py and project_config.py connect the functional directories.

## Scope and language

This is a code submission. Large spreadsheets, databases, trained models, the
portable runtime, and backups are available through the existing data distribution.
The prepare command copies selected artifacts into an isolated workspace.

Generated data and results go to workspace/. Set SUZHOU_WORKSPACE to change that
location. Original project directories are never implicit write targets.

The property-entry UI still loads the original citywide LightGBM. The selected
four-zone approach is the decay12 experiment in src/temporal/spatial_trial_v2.py.
Exporting its fitted models into the estimator remains a separate task.
Citywide SHAP files describe the saved citywide baseline.

Historical holdouts were reused during exploration. Confirm the final approach
on new transactions.
