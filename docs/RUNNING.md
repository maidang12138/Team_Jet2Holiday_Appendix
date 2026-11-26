# Execution guide

Use the root run.py entry point. Python 3.14 is the original interpreter.
Install requirements.txt in a virtual environment. requirements-original.txt
preserves the baseline release environment, which used scikit-learn 1.8.0.
The latest comparison was checked with 1.9.1. Load serialized models with the
versions recorded in their original experiment. Retraining under a different
version may change fitted predictions.

## Source-only checks

Run python run.py check. It prints package versions, parses Python files, audits
English comments/docstrings, and executes original preprocessing invariants.
The check needs the analysis dependencies and does not require data.

## Rebuild from raw data

Start with an empty workspace. Run these commands in order:

    python run.py prepare --source-project "PATH_TO_PROJECT" --raw-only
    python run.py import-data
    python run.py clean-initial
    python run.py clean-final
    python run.py baselines
    python run.py verify-baselines
    python run.py diagnostics
    python run.py catalog

The source project must contain 数据/苏州市副本.xlsx. The clean database is written
to workspace/core/database/housing.db. Baseline results are written to
workspace/core/outputs/experiment_20261014_v3/. The cleaning stages create
backups and refuse repeated completed stages. Select a fresh SUZHOU_WORKSPACE
for a full clean rerun.

## Reuse completed baseline artifacts

    python run.py prepare --source-project "PATH_TO_FORMAL_RELEASE"
    python run.py verify-baselines

Preparation copies missing data and artifacts and creates local baseline pointers
and a database fingerprint. Existing staged files are preserved. Select an empty
workspace when changing source projects. The formal release contains raw data
under 数据/, housing.db under 数据/ or database/, and baseline outputs under outputs/.
Staging can require substantial space because it includes models and explanations.

## Optimization experiments

    python run.py spatial
    python run.py temporal
    python run.py neighborhoods
    python run.py historical-prices

Run spatial before temporal. Temporal comparisons use the same saved spatial
holdout predictions. The group comparison precedes historical-price extensions.
Outputs are under workspace/experiments/spatial/, temporal/, and neighborhoods/.
Every candidate uses the original split and per-training-fold preprocessing.
Historical price selection is locked on validation before evaluating the fixed
holdout. Artifact filenames retain their historical identifiers.

The runner creates the baseline database fingerprint after a successful baseline
run or when preparing a completed project.

## Local dashboard

    python run.py dashboard --port 8795

Open http://127.0.0.1:8795/presentation, /research, or /estimate.
Stop the foreground server with Ctrl+C. The server needs the saved baseline
database, SHAP files, paired diagnostic JSON, boundary GeoJSON, and property
catalog. These are copied when preparing the completed distribution.
When rebuilding from raw data, diagnostics and catalog create their artifacts.
The existing Suzhou boundary GeoJSON is also needed for offline maps.

The property estimator uses the original saved citywide LightGBM.
The final four-zone experiment has its own evaluation artifacts and is not
automatically installed into the property estimator.

## Additional functions

Run python src/price_ranges/interval_experiment.py --help for conditional
price-range training. Set --root to the staged core folder and provide the
required query JSON.

src/inference/predict_saved_model.py accepts a saved baseline and database record
IDs. src/evaluation/finalize_experiment.py refreshes baseline figures and audits.
The baseline pipeline, serialized-model inference, and dashboard retain original
feature names and category values.
