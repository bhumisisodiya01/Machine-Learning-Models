# Demand Forecasting Experiment: Store Sales Time Series

## Objective

Forecast daily grocery sales for each store and product family using historical demand and known contextual variables. This is an offline experiment; no Kaggle submission file is generated.

## Dataset information

The data is from Kaggle's [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/) competition. The official task predicts sales for product families at individual stores. The training table has **3,000,888 rows**, covering **2013-01-01 to 2017-08-15**, with **54 stores** and **33 product families**. The median sales value is 11.00; 31.30% of rows have zero sales, so the target is zero-heavy and strongly right-skewed.

## Preprocessing and feature engineering

1. Parsed dates and used compact numeric/categorical data types where possible.
2. Joined store metadata (`city`, `state`, `type`, `cluster`) by store number.
3. Interpolated missing daily oil prices in date order and filled any boundary gaps.
4. Mapped active national holidays/events to all stores, regional events to stores in the matching state, and local events to stores in the matching city. Transferred entries are excluded from the active holiday flag; Work Day events are represented separately.
5. Extracted calendar features: year, month, day, day of week, day of year, ISO week, weekend flag, and a payday/month-end flag.
6. The four dates absent from all source series (December 25 in 2013–2016) were inserted as zero-sales closure days to preserve the daily calendar for lag calculation. Generated target-history features for each store-family series: sales lags at 1, 7, 14, and 28 days; trailing 7- and 28-day means; and trailing 7-day standard deviation. Every rolling feature is shifted by one day, so the current target is not included.
7. Kept categoricals as categorical inputs for LightGBM rather than one-hot encoding 3 million rows. No standardization is needed for tree-based models. Sales were transformed with `log1p` for model fitting, then converted back with `expm1` and clipped to non-negative values.

`transactions.csv` was inspected but not used as a same-day predictor because transaction counts for future forecast dates are not provided. This avoids relying on information unavailable at the time of a multi-day forecast.

## Train / validation / test protocol

The split is chronological, not random:

- **Training:** through 2017-07-15
- **Validation:** 2017-07-16 through 2017-07-31 (16 days)
- **Final test:** 2017-08-01 through 2017-08-15 (15 days)

The model is first trained through the training cutoff and compared with a 7-day seasonal-naive baseline on the validation block. A single log-space bias offset is estimated from the validation residuals to correct systematic under-forecasting; this offset is frozen and applied during final test forecasting. The model is then refit through the validation end date and evaluated on the later test block. Predictions within both blocks are recursive: after predicting one day, the predicted values—not the actual values—are used to build later lags in the same block. This is closer to a multi-day forecast and avoids within-block target leakage.

## Models

- **Baseline:** weekly seasonal naive forecast, using sales from the same store-family series seven days earlier. When the reference day is inside the forecast block, it uses the prior prediction.
- **Main model: LightGBM gradient-boosted decision trees.** LightGBM efficiently handles this large structured dataset, categorical store/product context, non-linear interactions, promotions, lagged sales, and calendar effects. Hyperparameters: `n_estimators=60`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=80`, `subsample=0.85`, `colsample_bytree=0.85`, L2 regularization 1.0, and random seed 42. Validation-derived log-bias offset used for the final test block: `0.09641`.

## Evaluation metrics

RMSLE is the primary metric because it evaluates errors on `log(1 + sales)`, giving relative errors more influence than raw large-volume errors. MAE and RMSE are included for absolute-error context. WAPE is total absolute error divided by total actual sales. Lower is better for all four metrics.

| Split | Model | Rows | RMSLE (lower is better) | MAE | RMSE | WAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| validation | Seasonal naive (lag 7) | 28,512 | 0.52692 | 67.654 | 272.886 | 14.13 |
| validation | LightGBM | 28,512 | 0.47573 | 171.456 | 642.563 | 35.81 |
| test | Seasonal naive (lag 7) | 26,730 | 0.61245 | 98.695 | 357.246 | 21.22 |
| test | LightGBM + validation log-bias calibration | 26,730 | 0.49122 | 112.042 | 423.708 | 24.09 |

## Results interpretation

Compare LightGBM against the seasonal-naive baseline separately on validation and test. A lower validation RMSLE supports the model choice; test RMSLE estimates performance on a later unseen period. Feature importance is saved in `feature_importance.csv` and `feature_importance.png` and should be interpreted as model reliance, not proof of causal effect. Daily aggregate comparisons and a sampled actual-vs-predicted plot are also saved.

## Output files

- `data_profile.json` / `data_profile.md`: source data description and checks.
- `metrics.csv`: baseline and LightGBM metrics for validation and test.
- `validation_predictions.csv` / `test_evaluation_predictions.csv`: internal held-out predictions with actual values for evaluation; not Kaggle submission files.
- `lightgbm_model.joblib`: final model fitted through the validation end date.
- `feature_importance.csv` / `.png`, daily forecast chart, scatter chart, and family-level test metrics.

## Limitations

This is a strong tabular ML experiment, not a guarantee of leaderboard-level accuracy. The validation and test periods are short recent blocks from the same retailer, which is suitable for a course experiment but may not represent longer seasonal shifts. Holiday mapping is rule-based, and same-day transactions are intentionally excluded to prevent target-date availability leakage. Model tuning is kept limited so the holdout test remains a genuine evaluation period.

## Reference

Kaggle, *Store Sales – Time Series Forecasting*, dataset description and file documentation: https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data
