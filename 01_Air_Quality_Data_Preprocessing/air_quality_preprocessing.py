# ============================================================
# AIML EXPERIMENT: DATA PREPROCESSING
# Dataset: AirQualityUCI
# ============================================================

import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder


# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------

data = pd.read_csv(
    "AirQualityUCI.csv",
    sep=";",
    decimal=","
)

print("=" * 75)
print("             DATA PREPROCESSING - AIR QUALITY DATASET")
print("=" * 75)

print("\n1. ORIGINAL DATASET")
print("-" * 75)

print("Number of Rows    :", data.shape[0])
print("Number of Columns :", data.shape[1])

print("\nFirst 5 Rows:")
print(data.head())


# ------------------------------------------------------------
# 2. REMOVE COMPLETELY EMPTY COLUMNS
# ------------------------------------------------------------

print("\n2. REMOVING EMPTY COLUMNS")
print("-" * 75)

empty_columns = data.columns[data.isnull().all()].tolist()

print("Empty Columns Found:", empty_columns)

data = data.dropna(axis=1, how="all")

print("Columns after removal:", data.shape[1])


# ------------------------------------------------------------
# 3. REPLACE -200 WITH NaN
# ------------------------------------------------------------

# In the AirQualityUCI dataset, -200 represents
# missing sensor values.

data = data.replace(-200, np.nan)

print("\n3. MISSING VALUES BEFORE IMPUTATION")
print("-" * 75)

missing_values = data.isnull().sum()

print(missing_values)

print("\nTotal Missing Values:",
      missing_values.sum())


# ------------------------------------------------------------
# 4. REMOVE DUPLICATE ROWS
# ------------------------------------------------------------

print("\n4. DUPLICATE ROWS")
print("-" * 75)

duplicate_rows = data.duplicated().sum()

print("Duplicate Rows Found:", duplicate_rows)

data = data.drop_duplicates()

print("Duplicate Rows Removed:", duplicate_rows)

print("Dataset Shape after removing duplicates:",
      data.shape)


# ------------------------------------------------------------
# 5. HANDLE DATE AND TIME
# ------------------------------------------------------------

print("\n5. DATE AND TIME PROCESSING")
print("-" * 75)

# Convert Date into datetime format
data["Date"] = pd.to_datetime(
    data["Date"],
    format="%d/%m/%Y",
    errors="coerce"
)

# Extract useful information from Date
data["Year"] = data["Date"].dt.year
data["Month"] = data["Date"].dt.month
data["Day"] = data["Date"].dt.day

# Convert Time into hour
data["Hour"] = pd.to_datetime(
    data["Time"],
    format="%H.%M.%S",
    errors="coerce"
).dt.hour

# Remove original Date and Time columns
data = data.drop(["Date", "Time"], axis=1)

print("Date and Time successfully converted into numerical features.")


# ------------------------------------------------------------
# 6. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ------------------------------------------------------------

print("\n6. FEATURE IDENTIFICATION")
print("-" * 75)

numerical_columns = data.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = data.select_dtypes(
    exclude=np.number
).columns.tolist()

print("Numerical Features:")
print(numerical_columns)

print("\nCategorical Features:")
print(categorical_columns)


# ------------------------------------------------------------
# 7. MISSING VALUE IMPUTATION
# ------------------------------------------------------------

print("\n7. MISSING VALUE IMPUTATION")
print("-" * 75)

# Median is used because it is less affected by outliers.

if len(numerical_columns) > 0:

    imputer = SimpleImputer(strategy="median")

    data[numerical_columns] = imputer.fit_transform(
        data[numerical_columns]
    )

print("Median imputation completed.")

print("\nMissing Values After Imputation:")
print(data.isnull().sum())

print("\nTotal Missing Values After Imputation:",
      data.isnull().sum().sum())


# ------------------------------------------------------------
# 8. CATEGORICAL DATA ENCODING
# ------------------------------------------------------------

print("\n8. CATEGORICAL DATA ENCODING")
print("-" * 75)

if len(categorical_columns) > 0:

    for column in categorical_columns:

        print("\nColumn:", column)

        print("Unique values:")
        print(data[column].unique())

        encoder = LabelEncoder()

        data[column] = encoder.fit_transform(
            data[column].astype(str)
        )

        print("Encoding completed.")

else:

    print("No categorical columns present in the dataset.")


# ------------------------------------------------------------
# 9. OUTLIER DETECTION USING IQR
# ------------------------------------------------------------

print("\n9. OUTLIER DETECTION USING IQR")
print("-" * 75)

total_outliers = 0

for column in numerical_columns:

    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = (
        (data[column] < lower_limit) |
        (data[column] > upper_limit)
    ).sum()

    total_outliers += outliers

    print(f"{column:20} : {outliers} outliers")

print("\nTotal Outliers Detected:", total_outliers)


# ------------------------------------------------------------
# 10. HANDLE OUTLIERS
# ------------------------------------------------------------

print("\n10. HANDLING OUTLIERS")
print("-" * 75)

for column in numerical_columns:

    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    # Replace extreme values with the IQR limits
    data[column] = data[column].clip(
        lower=lower_limit,
        upper=upper_limit
    )

print("Outliers handled using IQR clipping.")


# ------------------------------------------------------------
# 11. FEATURE SCALING
# ------------------------------------------------------------

print("\n11. FEATURE SCALING")
print("-" * 75)

print("Mean before scaling:")
print(data[numerical_columns].mean().round(2))

print("\nStandard Deviation before scaling:")
print(data[numerical_columns].std().round(2))

# Standardization
scaler = StandardScaler()

data[numerical_columns] = scaler.fit_transform(
    data[numerical_columns]
)

print("\nMean after scaling:")
print(data[numerical_columns].mean().round(2))

print("\nStandard Deviation after scaling:")
print(data[numerical_columns].std().round(2))


# ------------------------------------------------------------
# 12. FINAL DATASET INFORMATION
# ------------------------------------------------------------

print("\n12. FINAL PREPROCESSED DATASET")
print("-" * 75)

print("Final Number of Rows    :", data.shape[0])
print("Final Number of Columns :", data.shape[1])

print("\nFirst 5 Rows:")
print(data.head())


# ------------------------------------------------------------
# 13. FINAL DATA QUALITY CHECK
# ------------------------------------------------------------

print("\n13. FINAL DATA QUALITY CHECK")
print("-" * 75)

print("Missing Values :", data.isnull().sum().sum())
print("Duplicate Rows :", data.duplicated().sum())

print("\nData Types:")
print(data.dtypes)

print("\nPreprocessing Completed Successfully!")


# ------------------------------------------------------------
# 14. SAVE PREPROCESSED DATASET
# ------------------------------------------------------------

data.to_csv(
    "Preprocessed_AirQualityUCI.csv",
    index=False
)

print("\nPreprocessed dataset saved as:")
print("Preprocessed_AirQualityUCI.csv")

print("\n" + "=" * 75)
print("                    EXPERIMENT COMPLETED")
print("=" * 75)
