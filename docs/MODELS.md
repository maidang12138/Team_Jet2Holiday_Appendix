# Models and final selection

The fixed temporal holdout has 43,906 transactions from 1 January 2025 to
14 February 2026. Final fitting uses 205,996 earlier transactions.
Validation predicts 2023 and 2024 from earlier years.
The independent neighborhood holdout has 32,617 records from 986 held-out
neighborhoods. Monetary errors are in CNY 10,000.

| Fixed temporal model | MAE | RMSE |
| --- | ---: | ---: |
| OLS | 59.1682 | 93.8169 |
| Ridge | 59.1684 | 93.8174 |
| Citywide XGBoost | 31.8316 | 62.2447 |
| Citywide LightGBM | 29.5189 | 59.0416 |
| Four-zone LightGBM | 26.2210 | 54.9966 |
| Four-zone XGBoost | 27.2698 | 54.0261 |
| Four-zone LightGBM, latest 24 months | 26.3326 | 58.6391 |
| Four-zone LightGBM, recency weights | 25.5201 | 53.5253 |
| Four-zone LightGBM/XGBoost blend | 26.2891 | 54.1920 |
| Four-zone and district physical-cluster ensemble | 25.4485 | 55.2217 |
| Ensemble with historical unit-price tiers | 24.4868 | 53.9380 |

## Initial design

OLS and Ridge are linear references. XGBoost and LightGBM learn nonlinear
responses and feature interactions. They share 23 semantic predictors and
training-only preprocessing. The target is log price. Baseline parameters use
validation log-RMSE. Later structural comparisons use validation price-scale MAE.

## Selected fixed model

Four-zone LightGBM with decay12 weights assigns each training transaction weight
2 ** (-days_before_cutoff / 365.25). The weights also enter Duan smearing.
Coordinates determine the local model, with a citywide fallback for unsupported
locations or small local samples.

The historical tier ensemble improves MAE by 1.03 compared with this choice.
The chosen approach has slightly lower RMSE and average high-price
underprediction of 12.07, compared with 22.20 for the tier ensemble.
The choice also reduces neighborhood snapshot and expert maintenance.

For unseen neighborhoods, a separate validation-selected blend uses 75%
four-zone and 25% citywide LightGBM, reaching MAE 28.1597 and RMSE 63.4929.
This differs from the spatial/district ensemble.

Quarterly recency-weighted replay reaches MAE 20.0103 and includes prior-quarter
sales. It answers a different question from a single frozen fit.
High-price calibration worsens average underprediction and remains a comparison.
Realized-price-band models are conditional retrospective experiments.

Original SHAP outputs explain the original citywide models. The selected
four-zone model needs its own explanations. Historical test reuse means that
future confirmation on new transactions and a joint temporal-neighborhood
holdout remains necessary.
