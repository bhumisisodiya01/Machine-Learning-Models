"""Crop yield prediction: Decision Tree vs Random Forest regression.

Place crop_yield_dataset.csv in the same folder as this script, then run:
    python crop_yield_comparison.py

The split is chronological (earlier years for training, latest 20% of years
for testing) to reduce leakage in this district-year-crop dataset.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


DATA_FILE = Path(__file__).with_name("crop_yield_dataset.csv")
TARGET = "Yield"
RANDOM_STATE = 42


def make_preprocessor(numeric_columns, categorical_columns):
    """Build preprocessing separately for each model pipeline."""
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def main():
    if not DATA_FILE.exists():
        print(f"Dataset not found: {DATA_FILE}")
        print("Download crop_yield_dataset.csv and place it beside this script.")
        sys.exit(1)

    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' was not found. Available columns: "
            f"{df.columns.tolist()}"
        )
    if "Year" not in df.columns:
        raise ValueError("This script expects a 'Year' column for chronological splitting.")

    # Ensure the target and year columns are numeric and remove rows without them.
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df = df.dropna(subset=[TARGET, "Year"]).copy()

    if df.empty:
        raise ValueError("No usable rows remain after checking Yield and Year.")

    # Chronological 80:20 split by distinct years, not by randomly selected rows.
    years = np.sort(df["Year"].unique())
    if len(years) < 2:
        raise ValueError("At least two distinct years are required for the split.")
    split_index = min(max(int(0.80 * len(years)), 1), len(years) - 1)
    cutoff_year = years[split_index]

    train_df = df[df["Year"] < cutoff_year].copy()
    test_df = df[df["Year"] >= cutoff_year].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("The chronological split produced an empty train or test set.")

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    numeric_columns = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    print("\nDATASET SUMMARY")
    print("---------------")
    print(f"Rows used: {len(df):,}")
    print(f"Features used: {X_train.shape[1]}")
    print(f"Training rows: {len(X_train):,} (years before {cutoff_year:g})")
    print(f"Testing rows:  {len(X_test):,} (years {cutoff_year:g} onward)")
    print(f"Numeric features: {numeric_columns}")
    print(f"Categorical features: {categorical_columns}")

    models = {
        "Decision Tree": DecisionTreeRegressor(
            max_depth=20,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    fitted_models = {}
    result_rows = []
    prediction_table = pd.DataFrame({"Actual_Yield": y_test.reset_index(drop=True)})

    for model_name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    make_preprocessor(numeric_columns, categorical_columns),
                ),
                ("regressor", estimator),
            ]
        )

        print(f"\nTraining {model_name}...")
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        train_predictions = pipeline.predict(X_train)

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)
        train_r2 = r2_score(y_train, train_predictions)

        result_rows.append(
            {
                "Model": model_name,
                "MAE": mae,
                "MSE": mse,
                "RMSE": rmse,
                "Test_R2": r2,
                "Train_R2": train_r2,
            }
        )
        prediction_table[f"{model_name.replace(' ', '_')}_Prediction"] = predictions
        fitted_models[model_name] = pipeline

    results = pd.DataFrame(result_rows).sort_values("RMSE").reset_index(drop=True)

    print("\nMODEL PERFORMANCE (TEST SET)")
    print("----------------------------")
    print(results.to_string(index=False, formatters={
        "MAE": "{:.3f}".format,
        "MSE": "{:.3f}".format,
        "RMSE": "{:.3f}".format,
        "Test_R2": "{:.4f}".format,
        "Train_R2": "{:.4f}".format,
    }))

    results.to_csv("model_comparison_results.csv", index=False)
    prediction_table.to_csv("crop_yield_predictions.csv", index=False)
    print("\nSaved: model_comparison_results.csv")
    print("Saved: crop_yield_predictions.csv")

    # Plot the ten most important Random Forest input features.
    rf_pipeline = fitted_models["Random Forest"]
    feature_names = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipeline.named_steps["regressor"].feature_importances_
    top_indices = np.argsort(importances)[-10:]

    plt.figure(figsize=(10, 6))
    plt.barh(feature_names[top_indices], importances[top_indices])
    plt.xlabel("Feature importance")
    plt.ylabel("Input feature")
    plt.title("Top 10 Feature Importances — Random Forest")
    plt.tight_layout()
    plt.savefig("random_forest_feature_importance.png", dpi=200)
    plt.show()
    print("Saved: random_forest_feature_importance.png")

    best_model = results.iloc[0]["Model"]
    print(f"\nBest model by test RMSE: {best_model}")
    print("Note: lower MAE/RMSE and higher Test_R2 indicate better performance.")
    print("A large Train_R2 vs Test_R2 gap can indicate overfitting.")


if __name__ == "__main__":
    main()
