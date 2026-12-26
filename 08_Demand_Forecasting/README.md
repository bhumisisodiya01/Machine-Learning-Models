# Store Sales Demand Forecasting

An end-to-end **time-series demand forecasting experiment** using the
Kaggle *Store Sales -- Time Series Forecasting* dataset. The project
predicts daily grocery sales for each store and product family using
historical sales, promotions, calendar information, oil prices,
holidays, and store metadata.

> **Project type:** Offline machine-learning experiment\
> **Main model:** LightGBM Regressor\
> **Forecasting strategy:** Recursive multi-day forecasting\
> **Primary evaluation metric:** RMSLE

This experiment evaluates model performance on chronological validation
and test periods. It does **not** generate a Kaggle competition
submission file.

------------------------------------------------------------------------

## 1. Project objectives

-   Forecast daily sales for each store and product family.
-   Explore the effects of historical demand, promotions, calendar
    patterns, holidays, and store characteristics.
-   Compare LightGBM against a 7-day seasonal-naive baseline.
-   Evaluate forecasting performance without using actual sales from
    within a forecast period to construct later predictions.
-   Visualize prediction quality and identify the features most used by
    the trained model.

## 2. Dataset

The project uses the [Kaggle Store Sales -- Time Series Forecasting
dataset](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/).

The training data contains:

  Dataset characteristic                      Details
  ------------------------ --------------------------
  Training rows                             3,000,888
  Date range                 2013-01-01 to 2017-08-15
  Stores                                           54
  Product families                                 33
  Median sales                                  11.00
  Rows with zero sales                         31.30%

### Input files

-   `train.csv` --- historical sales, dates, store numbers, product
    families, and promotions.
-   `test.csv` --- competition test-period records.
-   `stores.csv` --- store city, state, type, and cluster.
-   `oil.csv` --- daily oil prices.
-   `holidays_events.csv` --- national, regional, and local
    holidays/events.
-   `transactions.csv` --- historical store transaction counts;
    inspected but not used as a same-day predictor because future
    transaction counts are unavailable.
-   `sample_submission.csv` --- submission-format reference only.

The raw dataset is not required to be committed to the repository. Keep
the downloaded dataset ZIP in the project folder or place the extracted
CSV files in the `data/` directory.

## 3. Methodology

### Data preprocessing

1.  Parsed date columns and optimized numeric and categorical data
    types.
2.  Joined store metadata using `store_nbr`.
3.  Interpolated missing daily oil prices and filled boundary gaps.
4.  Mapped national events to all stores, regional events to stores in
    the relevant state, and local events to stores in the relevant city.
5.  Excluded transferred holiday entries from the active holiday flag
    and represented Work Day events separately.
6.  Added the four source-wide missing December 25 dates (2013--2016) as
    zero-sales closure days for correct calendar-based lag calculations.

### Feature engineering

The model uses the following feature groups:

  -----------------------------------------------------------------------
  Feature group                       Examples
  ----------------------------------- -----------------------------------
  Store and product                   `store_nbr`, `family`, `city`,
                                      `state`, `type`, `cluster`

  Promotions and external context     `onpromotion`, `dcoilwtico`

  Holiday/event information           `is_holiday`,
                                      `holiday_event_count`,
                                      `is_work_day_event`

  Calendar features                   `year`, `month`, `day`,
                                      `dayofweek`, `dayofyear`,
                                      `weekofyear`, weekend and payday
                                      flags

  Lag features                        `lag_1`, `lag_7`, `lag_14`,
                                      `lag_28`

  Rolling statistics                  7-day and 28-day rolling means,
                                      7-day rolling standard deviation
  -----------------------------------------------------------------------

Rolling features are shifted by one day so that the current day's target
is not included. Categorical variables are passed directly to LightGBM;
standard scaling and one-hot encoding are not used.

Sales are transformed using `log1p` during training and converted back
using `expm1` for predictions. Forecasts are clipped to non-negative
values.

## 4. Models

### Seasonal-naive baseline

The baseline predicts sales using the same store-family series' sales
from seven days earlier. When the reference date falls within the
forecast period, the baseline uses its previous prediction.

### LightGBM

The main model is a LightGBM gradient-boosted decision-tree regressor.
It is used because it can efficiently model nonlinear relationships and
interactions in large structured datasets with categorical and numerical
features.

Key configuration:

  Parameter               Value
  --------------------- -------
  `n_estimators`             60
  `learning_rate`          0.05
  `num_leaves`               31
  `min_child_samples`        80
  `subsample`              0.85
  `colsample_bytree`       0.85
  `reg_lambda`              1.0
  `random_state`             42

A constant log-space bias adjustment is estimated from validation
residuals and then frozen for the final test forecast.

## 5. Train, validation, and test strategy

A chronological split is used instead of a random split to preserve the
time order.

  Split        Date range                          Duration
  ------------ -------------------------- -----------------
  Training     Through 2017-07-15           Historical data
  Validation   2017-07-16 to 2017-07-31             16 days
  Final test   2017-08-01 to 2017-08-15             15 days

Forecasts are generated recursively. After predicting a day, the model's
prediction is used to calculate the lag and rolling features for later
days in that same forecast block. Actual sales from within the
validation or test block are used only for evaluation, not as inputs for
subsequent predictions.

## 6. Evaluation metrics and results

RMSLE is the primary metric because it evaluates errors on the
logarithmic scale and gives relative errors more influence than raw
large-volume errors. MAE, RMSE, and WAPE provide additional
absolute-error context. **Lower values are better.**

  -------------------------------------------------------------------------------
  Split        Model                 RMSLE          MAE         RMSE         WAPE
  ------------ ------------- ------------- ------------ ------------ ------------
  Validation   Seasonal            0.52692       67.654      272.886       14.13%
               naive (lag 7)                                         

  Validation   LightGBM        **0.47573**      171.456      642.563       35.81%

  Test         Seasonal            0.61245       98.695      357.246       21.22%
               naive (lag 7)                                         

  Test         LightGBM +      **0.49122**      112.042      423.708       24.09%
               validation                                            
               log-bias                                              
               calibration                                           
  -------------------------------------------------------------------------------

### Result interpretation

On the held-out test period, calibrated LightGBM achieves a lower RMSLE
than the seasonal-naive baseline (0.49122 compared with 0.61245).
However, the seasonal-naive baseline performs better on MAE, RMSE, and
WAPE. Therefore, LightGBM improves the primary logarithmic metric but
does not outperform the baseline on every metric.

The scatter plot also shows that predictions tend to be closer to the
diagonal at lower sales values, while some high-sales observations are
underpredicted. This indicates that the model has difficulty capturing
some high-volume sales.

## 7. Visualizations

The following plots are generated by the experiment and should be stored
in the repository under `outputs/`.

### Actual vs. predicted sales

This sampled scatter plot compares actual sales with LightGBM
predictions. The dashed diagonal represents perfect predictions.

![Actual vs predicted
sales](outputs/test_actual_vs_predicted_scatter.png)

### Daily actual sales vs. recursive forecast

This chart compares total daily actual sales with the LightGBM recursive
forecast over the held-out test block.

![Daily actual vs predicted
sales](outputs/test_daily_actual_vs_predicted.png)

### LightGBM feature importance

The chart shows the 15 features with the highest split importance in the
trained LightGBM model. Lagged sales and rolling statistics are among
the most important features, indicating the model's reliance on recent
demand history.

![Top 15 LightGBM feature importances](outputs/feature_importance.png)

Feature importance describes how the model uses features; it does not
establish that a feature causes changes in sales.

## 8. Project structure

``` text
Store_Sales_Demand_Forecasting/
│
├── store_sales_forecasting.py
├── Store_Sales_Demand_Forecasting.ipynb
├── requirements.txt
├── README.md
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── stores.csv
│   ├── oil.csv
│   ├── holidays_events.csv
│   ├── transactions.csv
│   └── sample_submission.csv
│
└── outputs/
    ├── data_profile.json
    ├── data_profile.md
    ├── metrics.csv
    ├── validation_predictions.csv
    ├── test_evaluation_predictions.csv
    ├── lightgbm_model.joblib
    ├── feature_importance.csv
    ├── feature_importance.png
    ├── test_actual_vs_predicted_scatter.png
    ├── test_daily_actual_vs_predicted.png
    ├── test_metrics_by_family.csv
    └── experiment_report.md
```

The `data/` directory contains the source dataset files locally and may
be excluded from version control because of their size.

## 9. Installation and execution

### Requirements

-   Python 3.10 or newer
-   The packages listed in `requirements.txt`

Install dependencies:

``` bash
python -m pip install -r requirements.txt
```

### Run the Python pipeline

If the dataset ZIP is in the project folder:

``` bash
python store_sales_forecasting.py --zip-path "store-sales-time-series-forecasting.zip" --data-dir data --output-dir outputs --n-estimators 60 --threads 4
```

Replace the ZIP filename with the actual name or path of your downloaded
dataset archive.

If the seven CSV files have already been extracted into `data/`, run:

``` bash
python store_sales_forecasting.py --data-dir data --output-dir outputs --n-estimators 60 --threads 4
```

### Run the notebook

``` bash
jupyter notebook Store_Sales_Demand_Forecasting.ipynb
```

Update the notebook's dataset ZIP path if necessary, then run the
notebook cells from top to bottom.

The pipeline processes approximately three million training rows, so
runtime depends on the computer's CPU and available memory.

## 10. Output files

After a successful run, the `outputs/` directory contains:

-   `data_profile.json` and `data_profile.md` --- dataset summary and
    data checks.
-   `metrics.csv` --- validation and test metric comparison.
-   `validation_predictions.csv` --- validation predictions paired with
    actual values.
-   `test_evaluation_predictions.csv` --- final test predictions paired
    with actual values.
-   `lightgbm_model.joblib` --- final LightGBM model fitted through the
    validation end date.
-   `feature_importance.csv` and `feature_importance.png` --- feature
    importance values and chart.
-   `test_actual_vs_predicted_scatter.png` --- sampled
    actual-versus-predicted scatter plot.
-   `test_daily_actual_vs_predicted.png` --- daily aggregate forecast
    comparison.
-   `test_metrics_by_family.csv` --- test metrics grouped by product
    family.
-   `experiment_report.md` --- detailed experiment report.

The validation and test prediction files are internal evaluation
outputs, not Kaggle submission files.

## 11. Limitations and future improvements

-   The validation and test periods are relatively short and may not
    represent longer-term seasonal changes.
-   The model underpredicts some high-volume sales observations.
-   The seasonal-naive baseline performs better on the absolute-error
    metrics, even though LightGBM achieves better RMSLE.
-   Holiday and event mapping is rule-based.
-   Model tuning is intentionally limited to preserve the held-out test
    evaluation.

Possible future work includes testing additional boosting rounds and
hyperparameters, evaluating an ensemble of LightGBM and the
seasonal-naive baseline, and testing performance over longer forecast
periods.

## 12. Conclusion

This experiment demonstrates a complete machine-learning workflow for
store-level and product-family-level demand forecasting. It includes
data preprocessing, time-based feature engineering, chronological
validation, recursive forecasting, baseline comparison, evaluation, and
visualization. The calibrated LightGBM model improves test RMSLE over
the seasonal-naive baseline, while the baseline remains stronger on MAE,
RMSE, and WAPE. Reporting both strengths and limitations provides a
balanced evaluation of the forecasting system.

## Reference

Kaggle, [Store Sales -- Time Series
Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/).
