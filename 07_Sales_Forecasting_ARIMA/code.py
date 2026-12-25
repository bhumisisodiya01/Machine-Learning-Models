# Experiment 7: Sales Demand Forecasting using SARIMA, SARIMAX and XGBoost
# Dataset: Rossmann Store Sales
# Scope: Store 1 only, closed days removed, seasonal period s=6
# Test period: 15 June 2015 to 31 July 2015
#
# Install once if needed:
# pip install pandas numpy matplotlib scikit-learn statsmodels xgboost

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from xgboost import XGBRegressor


# ============================================================
# 1. LOAD DATA
# ============================================================

DATA_PATH = "train.zip"       # or "train.csv"
SEASONAL_PERIOD = 6

if DATA_PATH.lower().endswith(".zip"):
    df = pd.read_csv(DATA_PATH, compression="zip", low_memory=False)
else:
    df = pd.read_csv(DATA_PATH, low_memory=False)

df["Date"] = pd.to_datetime(df["Date"])

# Store 1 only, remove closed days, sort chronologically
df = (
    df[(df["Store"] == 1) & (df["Open"] == 1)]
    .sort_values("Date")
    .reset_index(drop=True)
)

TRAIN_END = pd.Timestamp("2015-06-14")
TEST_START = pd.Timestamp("2015-06-15")
TEST_END = pd.Timestamp("2015-07-31")

train_df = df[df["Date"] <= TRAIN_END].copy()
test_df = df[
    (df["Date"] >= TEST_START) &
    (df["Date"] <= TEST_END)
].copy()

# Keep actual dates separately for plotting and final evaluation.
# Statsmodels requires a supported index for forecasting. Because closed
# days were removed, the original Date index has gaps and no frequency.
# Therefore the models use a simple RangeIndex.
y_train_dates = train_df["Date"].copy()
y_test = test_df.set_index("Date")["Sales"].astype(float)

y_train = pd.Series(
    train_df["Sales"].astype(float).to_numpy(),
    index=pd.RangeIndex(len(train_df)),
    name="Sales"
)

print("Train rows:", len(train_df))
print("Test rows :", len(test_df))
print("Train dates:", train_df["Date"].min().date(), "to", train_df["Date"].max().date())
print("Test dates :", test_df["Date"].min().date(), "to", test_df["Date"].max().date())


# ============================================================
# 2. PART A - DATA UNDERSTANDING
# ============================================================

# Daily sales
plt.figure(figsize=(14, 5))
plt.plot(df["Date"], df["Sales"])
plt.title("Store 1 - Daily Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Average sales by day of week
dow_avg = train_df.groupby("DayOfWeek")["Sales"].mean()
plt.figure(figsize=(8, 5))
plt.bar(dow_avg.index.astype(str), dow_avg.values)
plt.title("Average Sales by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Average Sales")
plt.tight_layout()
plt.show()

# Average sales by month
month_avg = (
    train_df.assign(Month=train_df["Date"].dt.month)
    .groupby("Month")["Sales"]
    .mean()
)
plt.figure(figsize=(8, 5))
plt.plot(month_avg.index, month_avg.values, marker="o")
plt.title("Average Sales by Month")
plt.xlabel("Month")
plt.ylabel("Average Sales")
plt.xticks(range(1, 13))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Promo vs no promo
promo_avg = train_df.groupby("Promo")["Sales"].mean()
plt.figure(figsize=(7, 5))
plt.bar(
    ["No Promo", "Promo"],
    [promo_avg.get(0, np.nan), promo_avg.get(1, np.nan)]
)
plt.title("Average Sales: Promo vs No Promo")
plt.ylabel("Average Sales")
plt.tight_layout()
plt.show()

print("\nAverage sales by Promo:")
print(promo_avg)

# Seasonal decomposition
decomp = seasonal_decompose(
    y_train,
    model="additive",
    period=SEASONAL_PERIOD
)
fig = decomp.plot()
fig.set_size_inches(14, 9)
fig.suptitle("Seasonal Decomposition - Store 1", y=1.02)
plt.tight_layout()
plt.show()


# ============================================================
# 3. PART B - ADF, ACF, PACF
# ============================================================

adf_stat, adf_p, _, _, _, _ = adfuller(y_train.dropna())

print("\nADF Statistic:", adf_stat)
print("ADF p-value  :", adf_p)

d = 0 if adf_p < 0.05 else 1
print("Selected d   :", d)

series_for_acf = y_train.diff().dropna() if d == 1 else y_train

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
plot_acf(series_for_acf, lags=40, ax=ax[0])
ax[0].set_title("ACF")
plot_pacf(series_for_acf, lags=40, method="ywm", ax=ax[1])
ax[1].set_title("PACF")
plt.tight_layout()
plt.show()


# ============================================================
# 4. AIC-BASED SARIMA MODEL SELECTION
# ============================================================

def find_best_sarima(y, d, s=6):
    # Small manual grid: enough for a practical lab experiment
    orders = [
        (0, d, 1),
        (1, d, 0),
        (1, d, 1),
        (2, d, 1),
        (2, d, 2),
    ]
    seasonal_orders = [
        (0, 0, 1, s),
        (1, 0, 0, s),
        (1, 1, 1, s),
    ]

    rows = []

    for order in orders:
        for seasonal_order in seasonal_orders:
            try:
                model = SARIMAX(
                    y,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
                fit = model.fit(
                    method="lbfgs",
                    maxiter=200,
                    disp=False
                )

                rows.append([
                    order, seasonal_order, fit.aic
                ])
                print(
                    f"order={order}, seasonal={seasonal_order}, "
                    f"AIC={fit.aic:.2f}"
                )

            except Exception:
                pass

    if not rows:
        raise RuntimeError("No SARIMA model fitted successfully.")

    table = pd.DataFrame(
        rows,
        columns=["order", "seasonal_order", "AIC"]
    ).sort_values("AIC").reset_index(drop=True)

    return (
        table.loc[0, "order"],
        table.loc[0, "seasonal_order"],
        table
    )


best_order, best_seasonal_order, aic_table = find_best_sarima(
    y_train, d, SEASONAL_PERIOD
)

print("\nBest SARIMA order:", best_order)
print("Best seasonal order:", best_seasonal_order)
print("\nTop AIC models:")
print(aic_table.head(10))


# ============================================================
# 5. SARIMA FORECAST
# ============================================================

sarima_model = SARIMAX(
    y_train,
    order=best_order,
    seasonal_order=best_seasonal_order,
    enforce_stationarity=False,
    enforce_invertibility=False
)

sarima_fit = sarima_model.fit(
    method="lbfgs",
    maxiter=300,
    disp=False
)

sarima_pred = sarima_fit.get_forecast(
    steps=len(test_df)
).predicted_mean

# Attach the real test dates after forecasting.
sarima_pred = pd.Series(
    np.asarray(sarima_pred),
    index=y_test.index,
    name="SARIMA"
)


# ============================================================
# 6. SARIMAX WITH PROMO + SCHOOL HOLIDAY
# ============================================================

exog_train = train_df[["Promo", "SchoolHoliday"]].reset_index(drop=True)
exog_test = test_df[["Promo", "SchoolHoliday"]].reset_index(drop=True)

sarimax_model = SARIMAX(
    y_train,
    exog=exog_train,
    order=best_order,
    seasonal_order=best_seasonal_order,
    enforce_stationarity=False,
    enforce_invertibility=False
)

sarimax_fit = sarimax_model.fit(
    method="lbfgs",
    maxiter=300,
    disp=False
)

sarimax_pred = sarimax_fit.get_forecast(
    steps=len(test_df),
    exog=exog_test
).predicted_mean

# Attach the real test dates after forecasting.
sarimax_pred = pd.Series(
    np.asarray(sarimax_pred),
    index=y_test.index,
    name="SARIMAX"
)


# ============================================================
# 7. RESIDUAL DIAGNOSTICS
# ============================================================

sarima_resid = sarima_fit.resid.dropna()
sarimax_resid = sarimax_fit.resid.dropna()

print("\nSARIMA Ljung-Box test:")
print(acorr_ljungbox(sarima_resid, lags=[6, 12], return_df=True))

print("\nSARIMAX Ljung-Box test:")
print(acorr_ljungbox(sarimax_resid, lags=[6, 12], return_df=True))

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
plot_acf(sarima_resid, lags=40, ax=ax[0])
ax[0].set_title("SARIMA Residual ACF")
plot_acf(sarimax_resid, lags=40, ax=ax[1])
ax[1].set_title("SARIMAX Residual ACF")
plt.tight_layout()
plt.show()


# ============================================================
# 8. PART C - XGBOOST FEATURE ENGINEERING
# ============================================================

xgb_df = df.copy()

# Calendar features
xgb_df["day_of_week"] = xgb_df["Date"].dt.dayofweek
xgb_df["day_of_month"] = xgb_df["Date"].dt.day
xgb_df["month"] = xgb_df["Date"].dt.month
xgb_df["week_of_year"] = xgb_df["Date"].dt.isocalendar().week.astype(int)

# Encode StateHoliday
state_map = {
    "0": 0,
    "0.0": 0,
    "a": 1,
    "b": 2,
    "c": 3
}
xgb_df["StateHoliday"] = (
    xgb_df["StateHoliday"]
    .astype(str)
    .str.strip()
    .map(state_map)
    .fillna(0)
    .astype(int)
)

# Required lags
for lag in [42, 48, 72]:
    xgb_df[f"lag_{lag}"] = xgb_df["Sales"].shift(lag)

# Required rolling features on Sales shifted by 42
shifted_42 = xgb_df["Sales"].shift(42)

xgb_df["rolling_mean_6"] = shifted_42.rolling(6).mean()
xgb_df["rolling_std_6"] = shifted_42.rolling(6).std()
xgb_df["rolling_mean_24"] = shifted_42.rolling(24).mean()
xgb_df["rolling_std_24"] = shifted_42.rolling(24).std()

features = [
    "lag_42",
    "lag_48",
    "lag_72",
    "rolling_mean_6",
    "rolling_std_6",
    "rolling_mean_24",
    "rolling_std_24",
    "day_of_week",
    "day_of_month",
    "month",
    "week_of_year",
    "Promo",
    "StateHoliday",
    "SchoolHoliday",
]

# Training rows only; Customers is deliberately NOT included
xgb_train = xgb_df[
    xgb_df["Date"] <= TRAIN_END
].dropna(subset=features + ["Sales"]).copy()

X_train = xgb_train[features]
y_train_xgb = xgb_train["Sales"]

print("\nXGBoost training shape:", X_train.shape)
print("Features:", features)


# ============================================================
# 9. TRAIN XGBOOST
# ============================================================

xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=2,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    random_state=42,
    n_jobs=1
)

xgb_model.fit(X_train, y_train_xgb)
print("XGBoost training completed.")


# ============================================================
# 10. LEAKAGE-SAFE RECURSIVE XGBOOST FORECAST
# ============================================================

# Start with sales available only up to 14 June 2015.
# Actual test-period Sales are never used.
history_sales = train_df["Sales"].astype(float).tolist()
xgb_predictions = []

for _, row in test_df.iterrows():
    # Add a placeholder so shift(42) aligns with training creation.
    temp_sales = pd.Series(history_sales + [np.nan])
    shifted = temp_sales.shift(42)

    feature_row = {
        "lag_42": temp_sales.shift(42).iloc[-1],
        "lag_48": temp_sales.shift(48).iloc[-1],
        "lag_72": temp_sales.shift(72).iloc[-1],
        "rolling_mean_6": shifted.rolling(6).mean().iloc[-1],
        "rolling_std_6": shifted.rolling(6).std().iloc[-1],
        "rolling_mean_24": shifted.rolling(24).mean().iloc[-1],
        "rolling_std_24": shifted.rolling(24).std().iloc[-1],
        "day_of_week": row["Date"].dayofweek,
        "day_of_month": row["Date"].day,
        "month": row["Date"].month,
        "week_of_year": int(row["Date"].isocalendar().week),
        "Promo": row["Promo"],
        "StateHoliday": state_map.get(
            str(row["StateHoliday"]).strip(), 0
        ),
        "SchoolHoliday": row["SchoolHoliday"],
    }

    X_future = pd.DataFrame([feature_row])[features]
    pred = max(0, float(xgb_model.predict(X_future)[0]))

    xgb_predictions.append(pred)
    history_sales.append(pred)  # prediction becomes future history


xgb_pred = pd.Series(
    xgb_predictions,
    index=y_test.index
)

print("XGBoost recursive forecasting completed.")


# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

importance = pd.Series(
    xgb_model.feature_importances_,
    index=features
).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
importance.sort_values().plot(kind="barh")
plt.title("XGBoost Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

print("\nFeature importance:")
print(importance)


# ============================================================
# 12. PART D - MAE, RMSE, MAPE
# ============================================================

def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = y_true != 0
    return np.mean(
        np.abs(
            (y_true[mask] - y_pred[mask]) / y_true[mask]
        )
    ) * 100


def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape_value = mape(y_true, y_pred)
    return mae, rmse, mape_value


sarima_m = metrics(y_test, sarima_pred)
sarimax_m = metrics(y_test, sarimax_pred)
xgb_m = metrics(y_test, xgb_pred)

results = pd.DataFrame({
    "Model": ["SARIMA", "SARIMAX", "XGBoost"],
    "MAE": [sarima_m[0], sarimax_m[0], xgb_m[0]],
    "RMSE": [sarima_m[1], sarimax_m[1], xgb_m[1]],
    "MAPE (%)": [sarima_m[2], sarimax_m[2], xgb_m[2]],
})

print("\n================ MODEL COMPARISON ================")
print(results.round(2).to_string(index=False))


# ============================================================
# 13. ACTUAL VS PREDICTED - ONE GRAPH
# ============================================================

plt.figure(figsize=(15, 7))

plt.plot(
    y_test.index, y_test.values,
    label="Actual", linewidth=2
)
plt.plot(
    sarima_pred.index, sarima_pred.values,
    label="SARIMA"
)
plt.plot(
    sarimax_pred.index, sarimax_pred.values,
    label="SARIMAX"
)
plt.plot(
    xgb_pred.index, xgb_pred.values,
    label="XGBoost"
)

plt.title("Actual vs Predicted Sales - Store 1")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# 14. PROMOTION EFFECT SUMMARY
# ============================================================

actual_promo = pd.DataFrame({
    "Promo": test_df["Promo"].values,
    "Sales": y_test.values
})

pred_promo_sarima = pd.DataFrame({
    "Promo": test_df["Promo"].values,
    "Prediction": sarima_pred.values
})

pred_promo_sarimax = pd.DataFrame({
    "Promo": test_df["Promo"].values,
    "Prediction": sarimax_pred.values
})

pred_promo_xgb = pd.DataFrame({
    "Promo": test_df["Promo"].values,
    "Prediction": xgb_pred.values
})

print("\nAverage actual sales by Promo:")
print(actual_promo.groupby("Promo")["Sales"].mean())

print("\nAverage SARIMA prediction by Promo:")
print(pred_promo_sarima.groupby("Promo")["Prediction"].mean())

print("\nAverage SARIMAX prediction by Promo:")
print(pred_promo_sarimax.groupby("Promo")["Prediction"].mean())

print("\nAverage XGBoost prediction by Promo:")
print(pred_promo_xgb.groupby("Promo")["Prediction"].mean())


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n================ FINAL SUMMARY ================")
print("Lowest RMSE:", results.loc[results["RMSE"].idxmin(), "Model"])
print("Lowest MAE :", results.loc[results["MAE"].idxmin(), "Model"])
print("Lowest MAPE:", results.loc[results["MAPE (%)"].idxmin(), "Model"])

print("\nExperiment completed.")
