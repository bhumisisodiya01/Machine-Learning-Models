# ============================================================
# EXPERIMENT 6: INDUSTRIAL ENERGY CONSUMPTION PREDICTION
# Regression + Feature Selection
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------

df = pd.read_csv("Steel_industry_data.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns)

# ------------------------------------------------------------
# 2. DATA PREPROCESSING
# ------------------------------------------------------------

# Remove date because it is not directly used as a predictor
df = df.drop(columns=["date"])

# Target variable
target = "Usage_kWh"

X = df.drop(columns=[target])
y = df[target]

# Identify numerical and categorical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        )
    ]
)

# ------------------------------------------------------------
# 3. TRAIN-TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# ------------------------------------------------------------
# 4. BASELINE MODEL - LINEAR REGRESSION
# ------------------------------------------------------------

baseline_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

baseline_model.fit(X_train, y_train)

# Predictions
y_pred_baseline = baseline_model.predict(X_test)

# Evaluation function
def evaluate_model(y_true, y_pred, model_name):

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print("\n--------------------------------")
    print(model_name)
    print("--------------------------------")
    print("MAE  :", mae)
    print("MSE  :", mse)
    print("RMSE :", rmse)
    print("R²   :", r2)

    return mae, mse, rmse, r2


baseline_results = evaluate_model(
    y_test,
    y_pred_baseline,
    "Baseline Linear Regression"
)

# ------------------------------------------------------------
# 5. FEATURE SELECTION USING SELECTKBEST
# ------------------------------------------------------------

# First transform the data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

print("\nTotal Features After Encoding:",
      len(feature_names))

# Select top 7 features
k = 7

selector = SelectKBest(
    score_func=f_regression,
    k=k
)

X_train_selected = selector.fit_transform(
    X_train_processed,
    y_train
)

X_test_selected = selector.transform(
    X_test_processed
)

# Selected feature names
selected_features = feature_names[
    selector.get_support()
]

print("\nSelected Features:")
for i, feature in enumerate(selected_features, 1):
    print(i, ".", feature)

# ------------------------------------------------------------
# 6. LINEAR REGRESSION WITH SELECTED FEATURES
# ------------------------------------------------------------

selected_model = LinearRegression()

selected_model.fit(
    X_train_selected,
    y_train
)

y_pred_selected = selected_model.predict(
    X_test_selected
)

selected_results = evaluate_model(
    y_test,
    y_pred_selected,
    "Linear Regression + SelectKBest"
)

# ------------------------------------------------------------
# 7. RANDOM FOREST REGRESSION
# ------------------------------------------------------------

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(
    X_train_processed,
    y_train
)

y_pred_rf = rf_model.predict(
    X_test_processed
)

rf_results = evaluate_model(
    y_test,
    y_pred_rf,
    "Random Forest Regression"
)

# ------------------------------------------------------------
# 8. RANDOM FOREST WITH SELECTED FEATURES
# ------------------------------------------------------------

rf_selected = RandomForestRegressor(
    n_estimators=100,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

rf_selected.fit(
    X_train_selected,
    y_train
)

y_pred_rf_selected = rf_selected.predict(
    X_test_selected
)

rf_selected_results = evaluate_model(
    y_test,
    y_pred_rf_selected,
    "Random Forest + SelectKBest"
)

# ------------------------------------------------------------
# 9. MODEL COMPARISON
# ------------------------------------------------------------

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Linear Regression + SelectKBest",
        "Random Forest",
        "Random Forest + SelectKBest"
    ],
    "MAE": [
        baseline_results[0],
        selected_results[0],
        rf_results[0],
        rf_selected_results[0]
    ],
    "MSE": [
        baseline_results[1],
        selected_results[1],
        rf_results[1],
        rf_selected_results[1]
    ],
    "RMSE": [
        baseline_results[2],
        selected_results[2],
        rf_results[2],
        rf_selected_results[2]
    ],
    "R2 Score": [
        baseline_results[3],
        selected_results[3],
        rf_results[3],
        rf_selected_results[3]
    ]
})

print("\n======================================")
print("MODEL COMPARISON")
print("======================================")

print(results.to_string(index=False))

# ------------------------------------------------------------
# 10. FEATURE IMPORTANCE FROM RANDOM FOREST
# ------------------------------------------------------------

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n======================================")
print("FEATURE IMPORTANCE")
print("======================================")

print(feature_importance.to_string(index=False))

# Plot top 10 features
top_features = feature_importance.head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 10 Important Features")

plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 11. ACTUAL VS PREDICTED PLOT
# ------------------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred_rf_selected,
    alpha=0.5
)

plt.xlabel("Actual Energy Consumption")
plt.ylabel("Predicted Energy Consumption")

plt.title(
    "Actual vs Predicted Energy Consumption"
)

# Perfect prediction line
minimum = min(y_test.min(), y_pred_rf_selected.min())
maximum = max(y_test.max(), y_pred_rf_selected.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 12. RESIDUAL PLOT
# ------------------------------------------------------------

residuals = y_test - y_pred_rf_selected

plt.figure(figsize=(8, 6))

plt.scatter(
    y_pred_rf_selected,
    residuals,
    alpha=0.5
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Energy Consumption")
plt.ylabel("Residual")

plt.title("Residual/Error Plot")

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 13. FINAL SELECTED FEATURES
# ------------------------------------------------------------

print("\n======================================")
print("FINAL SELECTED FEATURES")
print("======================================")

for i, feature in enumerate(selected_features, 1):
    print(f"{i}. {feature}")

print("\nExperiment Completed Successfully!")