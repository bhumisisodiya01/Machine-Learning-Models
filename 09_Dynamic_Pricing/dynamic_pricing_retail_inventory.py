from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore", category=FutureWarning)

# -----------------------------------------------------------------------------
# 1. Load dataset and show exactly which file is being used
# -----------------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent / "retail_store_inventory.csv"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_PATH.name}.\n"
        f"Expected location: {DATA_PATH}\n"
        "Keep the CSV in the same folder as this Python script."
    )

print("CSV file being used:", DATA_PATH.resolve())

# Read dates as they are in the CSV first. Convert them explicitly below.
df = pd.read_csv(DATA_PATH)
print("Original dataset shape:", df.shape)
print("Original row count:", len(df))

original_rows = len(df)

# -----------------------------------------------------------------------------
# 2. Rename columns
# -----------------------------------------------------------------------------
rename_map = {
    "Date": "date",
    "Store ID": "store_id",
    "Product ID": "product_id",
    "Category": "category",
    "Region": "region",
    "Inventory Level": "inventory_level",
    "Units Sold": "units_sold",
    "Units Ordered": "units_ordered",
    "Demand Forecast": "demand_forecast",
    "Price": "price",
    "Discount": "discount_pct",
    "Weather Condition": "weather_condition",
    "Holiday/Promotion": "promotion",
    "Competitor Pricing": "competitor_price",
    "Seasonality": "seasonality",
}
df = df.rename(columns=rename_map)

required_columns = [
    "date", "store_id", "product_id", "category", "region",
    "inventory_level", "units_sold", "price", "discount_pct",
    "weather_condition", "promotion", "competitor_price", "seasonality",
]

missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    raise ValueError(
        f"Required columns are missing: {missing_columns}\n"
        f"Columns found in CSV: {df.columns.tolist()}"
    )

# -----------------------------------------------------------------------------
# 3. Clean dates, with a row count after each operation
# -----------------------------------------------------------------------------
# The supplied CSV uses dates like 01-01-2022 (day-month-year).
# Try that exact format first. If the CSV contains another valid date format,
# fall back to general Pandas date parsing.
date_text = df["date"].astype("string").str.strip()
parsed_dates = pd.to_datetime(date_text, format="%d-%m-%Y", errors="coerce")

fallback_mask = parsed_dates.isna() & date_text.notna()
if fallback_mask.any():
    parsed_dates.loc[fallback_mask] = pd.to_datetime(
        date_text.loc[fallback_mask], errors="coerce"
    )

df["date"] = parsed_dates
invalid_dates = int(df["date"].isna().sum())
print(f"Rows with invalid/missing dates: {invalid_dates}")

df = df.dropna(subset=["date"]).copy()
print("Rows after date cleaning:", len(df))

# -----------------------------------------------------------------------------
# 4. Convert numeric columns and report conversion failures
# -----------------------------------------------------------------------------
numeric_columns = [
    "inventory_level", "units_sold", "units_ordered", "demand_forecast",
    "price", "discount_pct", "promotion", "competitor_price",
]

for col in numeric_columns:
    if col in df.columns:
        original_nonmissing = df[col].notna()
        converted = pd.to_numeric(df[col], errors="coerce")
        conversion_failures = int((original_nonmissing & converted.isna()).sum())
        if conversion_failures:
            print(f"Non-numeric values converted to missing in {col}: {conversion_failures}")
        df[col] = converted

# -----------------------------------------------------------------------------
# 5. Check and remove duplicate product-store-date records
# -----------------------------------------------------------------------------
duplicate_mask = df.duplicated(
    subset=["date", "product_id", "store_id"], keep="first"
)
duplicate_count = int(duplicate_mask.sum())
print("Duplicate date-product-store records:", duplicate_count)

df = df.drop_duplicates(
    subset=["date", "product_id", "store_id"], keep="first"
).copy()
print("Rows after duplicate removal:", len(df))

# -----------------------------------------------------------------------------
# 6. Check and remove rows missing required fields
# -----------------------------------------------------------------------------
missing_by_required_column = df[required_columns].isna().sum()
print("\nMissing values in required columns before removal:")
print(missing_by_required_column[missing_by_required_column > 0]
      if (missing_by_required_column > 0).any() else "None")

missing_required_mask = df[required_columns].isna().any(axis=1)
missing_required_count = int(missing_required_mask.sum())
print("Rows missing one or more required values:", missing_required_count)

df = df.dropna(subset=required_columns).copy()
print("Rows after required-field cleaning:", len(df))

# -----------------------------------------------------------------------------
# 7. Apply validity checks and report each one separately
# -----------------------------------------------------------------------------
invalid_price = df["price"] <= 0
invalid_sales = df["units_sold"] < 0
invalid_inventory = df["inventory_level"] < 0
invalid_competitor_price = df["competitor_price"] <= 0

print("\nRows failing individual validity checks (counts may overlap):")
print("Price <= 0:", int(invalid_price.sum()))
print("Units sold < 0:", int(invalid_sales.sum()))
print("Inventory level < 0:", int(invalid_inventory.sum()))
print("Competitor price <= 0:", int(invalid_competitor_price.sum()))

invalid_any = (
    invalid_price | invalid_sales | invalid_inventory | invalid_competitor_price
)
print("Unique rows removed by validity checks:", int(invalid_any.sum()))

df = df.loc[~invalid_any].copy()
print("Rows after validity filters:", len(df))

if df.empty:
    raise ValueError("No usable rows remain after cleaning.")

rows_after_cleaning = len(df)
rows_removed_basic = original_rows - rows_after_cleaning
print("\nBASIC CLEANING SUMMARY")
print(f"Original rows: {original_rows:,}")
print(f"Rows after basic cleaning: {rows_after_cleaning:,}")
print(f"Rows removed during basic cleaning: {rows_removed_basic:,}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Unique products: {df['product_id'].nunique()}")
print(f"Unique stores: {df['store_id'].nunique()}")

# This dataset was previously verified as 73,100 rows with no missing values,
# duplicate keys, invalid dates, or rows failing the validity checks. If a
# large unexplained drop occurs, stop rather than silently train on fewer rows.
if original_rows == 73100 and rows_after_cleaning < 0.95 * original_rows:
    raise ValueError(
        f"Unexpected large reduction: {original_rows:,} -> "
        f"{rows_after_cleaning:,} rows during basic cleaning. "
        "Read the diagnostic counts above. Check that this CSV is the expected "
        "retail_store_inventory.csv and that no extra filters were added."
    )

# -----------------------------------------------------------------------------
# 8. Convert categorical columns
# -----------------------------------------------------------------------------
categorical_columns = [
    "category", "region", "weather_condition", "seasonality"
]
for col in categorical_columns:
    df[col] = df[col].astype("string").fillna("Unknown").astype("category")

# Keep product/store histories ordered by date.
df = df.sort_values(
    ["product_id", "store_id", "date"]
).reset_index(drop=True)

# -----------------------------------------------------------------------------
# 9. Feature engineering
# -----------------------------------------------------------------------------
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek  # Monday=0, Sunday=6
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

df["price_diff"] = df["price"] - df["competitor_price"]

grp = df.groupby(["product_id", "store_id"], sort=False)["units_sold"]
df["sales_lag_1"] = grp.shift(1)
df["sales_lag_7"] = grp.shift(7)
df["sales_avg_7"] = grp.transform(
    lambda sales: sales.shift(1).rolling(window=7, min_periods=7).mean()
)

df["stock_cover_days"] = df["inventory_level"] / (df["sales_avg_7"] + 1)

rows_before_lags = len(df)
df = df.dropna(subset=["sales_lag_7", "sales_avg_7"]).reset_index(drop=True)
rows_after_lags = len(df)

print("\nFEATURE ENGINEERING SUMMARY")
print("Rows before lag-feature removal:", rows_before_lags)
print("Rows removed because of insufficient sales history:", rows_before_lags - rows_after_lags)
print("Rows after feature engineering:", rows_after_lags)

print("\nFeature engineering preview")
print(
    df[[
        "date", "product_id", "store_id", "price", "price_diff",
        "sales_lag_1", "sales_avg_7", "units_sold"
    ]].head()
)

# -----------------------------------------------------------------------------
# 10. Chronological train / validation / test split (70% / 15% / 15% by date)
# -----------------------------------------------------------------------------
unique_dates = np.sort(df["date"].dropna().unique())
if len(unique_dates) < 10:
    raise ValueError("There are too few unique dates for a chronological split.")

train_cut_index = int(len(unique_dates) * 0.70) - 1
valid_cut_index = int(len(unique_dates) * 0.85) - 1
train_cut_index = max(0, train_cut_index)
valid_cut_index = max(train_cut_index + 1, valid_cut_index)
valid_cut_index = min(valid_cut_index, len(unique_dates) - 2)

train_end = pd.Timestamp(unique_dates[train_cut_index])
valid_end = pd.Timestamp(unique_dates[valid_cut_index])

train = df[df["date"] <= train_end].copy()
valid = df[(df["date"] > train_end) & (df["date"] <= valid_end)].copy()
test = df[df["date"] > valid_end].copy()

if train.empty or valid.empty or test.empty:
    raise ValueError("The chronological split produced an empty dataset.")

assert train["date"].max() < valid["date"].min()
assert valid["date"].max() < test["date"].min()

print("\nCHRONOLOGICAL SPLIT")
for name, part in [("Train", train), ("Valid", valid), ("Test", test)]:
    print(
        f"{name}: {part['date'].min().date()} to {part['date'].max().date()} "
        f"({len(part):,} rows)"
    )
print("Total rows in train/validation/test:", len(train) + len(valid) + len(test))

# -----------------------------------------------------------------------------
# 11. Train LightGBM
# -----------------------------------------------------------------------------
features = [
    "price", "competitor_price", "price_diff", "discount_pct",
    "promotion", "month", "day_of_week", "is_weekend",
    "sales_lag_1", "sales_lag_7", "sales_avg_7", "inventory_level",
    "category", "region", "weather_condition", "seasonality",
]
target = "units_sold"

X_train, y_train = train[features], train[target]
X_valid, y_valid = valid[features], valid[target]
X_test, y_test = test[features], test[target]

monotone = [-1 if feature == "price" else 0 for feature in features]

model = lgb.LGBMRegressor(
    objective="poisson",
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=30,
    monotone_constraints=monotone,
    random_state=42,
    verbose=-1,
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric="l1",
    callbacks=[
        lgb.early_stopping(50),
        lgb.log_evaluation(100),
    ],
)

# -----------------------------------------------------------------------------
# 12. Test evaluation and baseline comparison
# -----------------------------------------------------------------------------
pred = model.predict(X_test)
baseline = X_test["sales_avg_7"]

print("\nTEST-SET EVALUATION")
for name, prediction in [
    ("LightGBM", pred),
    ("7-day avg baseline", baseline),
]:
    mae = mean_absolute_error(y_test, prediction)
    rmse = mean_squared_error(y_test, prediction) ** 0.5
    print(f"{name:20s} MAE = {mae:8.3f}   RMSE = {rmse:8.3f}")

importance = pd.Series(model.feature_importances_, index=features)
print("\nTOP 8 FEATURE IMPORTANCES")
print(importance.sort_values(ascending=False).head(8))

print("\nExperiment completed.")
