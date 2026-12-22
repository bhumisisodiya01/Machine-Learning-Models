# ============================================================
# AIML EXPERIMENT: ANOMALY DETECTION
# Dataset: AirQualityUCI
# ============================================================

from builtins import print

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score


# ------------------------------------------------------------
# 1. LOAD PREPROCESSED DATASET
# ------------------------------------------------------------

data = pd.read_csv("Preprocessed_AirQualityUCI.csv")

print("=" * 75)
print("             ANOMALY DETECTION - AIR QUALITY DATASET")
print("=" * 75)

print("\n1. DATASET INFORMATION")
print("-" * 75)

print("Number of Rows    :", data.shape[0])
print("Number of Columns :", data.shape[1])

print("\nColumns:")
print(data.columns.tolist())


# ------------------------------------------------------------
# 2. FEATURE SELECTION
# ------------------------------------------------------------

print("\n2. FEATURE SELECTION")
print("-" * 75)

remove_columns = [
    "NMHC(GT)",
    "Year",
    "Month",
    "Day",
    "Hour"
]

features = data.drop(
    columns=remove_columns,
    errors="ignore"
)

print("Removed Features:")
print(remove_columns)

print("\nFeatures used for anomaly detection:")
print(features.columns.tolist())

print("\nNumber of features used:",
      features.shape[1])


# ------------------------------------------------------------
# 3. HANDLE MISSING VALUES
# ------------------------------------------------------------

print("\n3. MISSING VALUE CHECK")
print("-" * 75)

missing_values = features.isnull().sum().sum()

print("Missing values:", missing_values)

if missing_values > 0:

    features = features.fillna(
        features.median()
    )

    print("Missing values handled using median.")

else:

    print("No missing values found.")


# ------------------------------------------------------------
# 4. PREPARE INPUT DATA
# ------------------------------------------------------------

print("\n4. INPUT DATA")
print("-" * 75)

X = features.values

print("Number of samples :", X.shape[0])
print("Number of features:", X.shape[1])


# ============================================================
# 5. CREATE IQR REFERENCE LABEL
# ============================================================

print("\n5. CREATING IQR REFERENCE LABEL")
print("-" * 75)

Q1 = features.quantile(0.25)
Q3 = features.quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

iqr_outliers = (
    (features < lower_limit) |
    (features > upper_limit)
)

# If an observation is an outlier in at least
# one feature, it is considered an anomaly.

reference_labels = (
    iqr_outliers.any(axis=1)
).astype(int)

reference_anomalies = np.sum(
    reference_labels == 1
)

reference_normal = np.sum(
    reference_labels == 0
)

print("Reference normal observations :",
      reference_normal)

print("Reference anomalies           :",
      reference_anomalies)

print("Reference anomaly percentage   :",
      round(
          reference_anomalies / len(X) * 100,
          2
      ),
      "%")


# ============================================================
# 6. ISOLATION FOREST
# ============================================================

print("\n6. ISOLATION FOREST")
print("-" * 75)

start_time = time.time()

isolation_forest = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42
)

if_labels = isolation_forest.fit_predict(X)

if_time = time.time() - start_time

# -1 = anomaly
#  1 = normal

if_predictions = (
    if_labels == -1
).astype(int)

if_anomalies = np.sum(
    if_predictions == 1
)

if_normal = np.sum(
    if_predictions == 0
)

if_accuracy = accuracy_score(
    reference_labels,
    if_predictions
)

print("Normal observations :", if_normal)
print("Anomalies detected  :", if_anomalies)

print(
    "Anomaly percentage  :",
    round(if_anomalies / len(X) * 100, 2),
    "%"
)

print(
    "Accuracy             :",
    round(if_accuracy * 100, 2),
    "%"
)

print(
    "Execution time       :",
    round(if_time, 4),
    "seconds"
)


# ============================================================
# 7. LOCAL OUTLIER FACTOR
# ============================================================

print("\n7. LOCAL OUTLIER FACTOR")
print("-" * 75)

start_time = time.time()

lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.05
)

lof_labels = lof.fit_predict(X)

lof_time = time.time() - start_time

# -1 = anomaly
#  1 = normal

lof_predictions = (
    lof_labels == -1
).astype(int)

lof_anomalies = np.sum(
    lof_predictions == 1
)

lof_normal = np.sum(
    lof_predictions == 0
)

lof_accuracy = accuracy_score(
    reference_labels,
    lof_predictions
)

print("Normal observations :", lof_normal)
print("Anomalies detected  :", lof_anomalies)

print(
    "Anomaly percentage  :",
    round(lof_anomalies / len(X) * 100, 2),
    "%"
)

print(
    "Accuracy             :",
    round(lof_accuracy * 100, 2),
    "%"
)

print(
    "Execution time       :",
    round(lof_time, 4),
    "seconds"
)


# ============================================================
# 8. ONE-CLASS SVM
# ============================================================

print("\n8. ONE-CLASS SVM")
print("-" * 75)

start_time = time.time()

one_class_svm = OneClassSVM(
    kernel="rbf",
    gamma="scale",
    nu=0.05
)

svm_labels = one_class_svm.fit_predict(X)

svm_time = time.time() - start_time

# -1 = anomaly
#  1 = normal

svm_predictions = (
    svm_labels == -1
).astype(int)

svm_anomalies = np.sum(
    svm_predictions == 1
)

svm_normal = np.sum(
    svm_predictions == 0
)

svm_accuracy = accuracy_score(
    reference_labels,
    svm_predictions
)

print("Normal observations :", svm_normal)
print("Anomalies detected  :", svm_anomalies)

print(
    "Anomaly percentage  :",
    round(svm_anomalies / len(X) * 100, 2),
    "%"
)

print(
    "Accuracy             :",
    round(svm_accuracy * 100, 2),
    "%"
)

print(
    "Execution time       :",
    round(svm_time, 4),
    "seconds"
)


# ============================================================
# 9. COMPARISON TABLE
# ============================================================

print("\n9. ALGORITHM COMPARISON")
print("-" * 75)

results = pd.DataFrame({

    "Algorithm": [
        "Isolation Forest",
        "Local Outlier Factor",
        "One-Class SVM"
    ],

    "Anomalies Detected": [
        if_anomalies,
        lof_anomalies,
        svm_anomalies
    ],

    "Anomaly Percentage": [
        round(
            if_anomalies / len(X) * 100,
            2
        ),

        round(
            lof_anomalies / len(X) * 100,
            2
        ),

        round(
            svm_anomalies / len(X) * 100,
            2
        )
    ],

    "Accuracy (%)": [
        round(if_accuracy * 100, 2),
        round(lof_accuracy * 100, 2),
        round(svm_accuracy * 100, 2)
    ],

    "Execution Time (s)": [
        round(if_time, 4),
        round(lof_time, 4),
        round(svm_time, 4)
    ]
})

print(
    results.to_string(index=False)
)


# ============================================================
# 10. SAVE RESULTS
# ============================================================

print("\n10. SAVING RESULTS")
print("-" * 75)

output_data = data.copy()

output_data["Reference_Anomaly"] = reference_labels

output_data["IsolationForest"] = if_labels
output_data["LOF"] = lof_labels
output_data["OneClassSVM"] = svm_labels

output_data.to_csv(
    "AirQuality_Anomaly_Results.csv",
    index=False
)

print(
    "Results saved as:",
    "AirQuality_Anomaly_Results.csv"
)


# ============================================================
# 11. PCA
# ============================================================

print("\n11. PCA FOR VISUALIZATION")
print("-" * 75)

pca = PCA(
    n_components=2
)

X_pca = pca.fit_transform(X)

pc1_variance = (
    pca.explained_variance_ratio_[0] * 100
)

pc2_variance = (
    pca.explained_variance_ratio_[1] * 100
)

print(
    "PC1 variance explained:",
    round(pc1_variance, 2),
    "%"
)

print(
    "PC2 variance explained:",
    round(pc2_variance, 2),
    "%"
)

print(
    "Total variance represented:",
    round(
        pc1_variance + pc2_variance,
        2
    ),
    "%"
)


# ============================================================
# 12. ISOLATION FOREST - PCA GRAPH
# ============================================================

print("\n12. ISOLATION FOREST VISUALIZATION")
print("-" * 75)

normal_mask = if_predictions == 0
anomaly_mask = if_predictions == 1

plt.figure(figsize=(10, 6))

plt.scatter(
    X_pca[normal_mask, 0],
    X_pca[normal_mask, 1],
    color="blue",
    s=10,
    label="Normal"
)

plt.scatter(
    X_pca[anomaly_mask, 0],
    X_pca[anomaly_mask, 1],
    color="red",
    s=20,
    label="Anomaly"
)

plt.xlabel(
    f"PC1 ({pc1_variance:.1f}% variance)"
)

plt.ylabel(
    f"PC2 ({pc2_variance:.1f}% variance)"
)

plt.title(
    "Isolation Forest - Anomalies"
)

plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# 13. LOF - PCA GRAPH
# ============================================================

print("\n13. LOF VISUALIZATION")
print("-" * 75)

normal_mask = lof_predictions == 0
anomaly_mask = lof_predictions == 1

plt.figure(figsize=(10, 6))

plt.scatter(
    X_pca[normal_mask, 0],
    X_pca[normal_mask, 1],
    color="blue",
    s=10,
    label="Normal"
)

plt.scatter(
    X_pca[anomaly_mask, 0],
    X_pca[anomaly_mask, 1],
    color="red",
    s=20,
    label="Anomaly"
)

plt.xlabel(
    f"PC1 ({pc1_variance:.1f}% variance)"
)

plt.ylabel(
    f"PC2 ({pc2_variance:.1f}% variance)"
)

plt.title(
    "LOF - Anomalies"
)

plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# 14. ONE-CLASS SVM - PCA GRAPH
# ============================================================

print("\n14. ONE-CLASS SVM VISUALIZATION")
print("-" * 75)

normal_mask = svm_predictions == 0
anomaly_mask = svm_predictions == 1

plt.figure(figsize=(10, 6))

plt.scatter(
    X_pca[normal_mask, 0],
    X_pca[normal_mask, 1],
    color="blue",
    s=10,
    label="Normal"
)

plt.scatter(
    X_pca[anomaly_mask, 0],
    X_pca[anomaly_mask, 1],
    color="red",
    s=20,
    label="Anomaly"
)

plt.xlabel(
    f"PC1 ({pc1_variance:.1f}% variance)"
)

plt.ylabel(
    f"PC2 ({pc2_variance:.1f}% variance)"
)

plt.title(
    "One-Class SVM - Anomalies"
)

plt.legend()

plt.tight_layout()
plt.show()


# ============================================================
# 15. ACCURACY COMPARISON GRAPH
# ============================================================

print("\n15. ACCURACY COMPARISON")
print("-" * 75)

algorithms = [
    "Isolation Forest",
    "LOF",
    "One-Class SVM"
]

accuracy_values = [
    if_accuracy * 100,
    lof_accuracy * 100,
    svm_accuracy * 100
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    algorithms,
    accuracy_values
)

plt.xlabel(
    "Anomaly Detection Technique"
)

plt.ylabel(
    "Accuracy (%)"
)

plt.title(
    "Accuracy Comparison of Anomaly Detection Techniques"
)

plt.ylim(0, 100)

for bar, value in zip(
    bars,
    accuracy_values
):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n16. FINAL SUMMARY")
print("-" * 75)

print(
    "Isolation Forest Accuracy :",
    round(if_accuracy * 100, 2),
    "%"
)

print(
    "LOF Accuracy              :",
    round(lof_accuracy * 100, 2),
    "%"
)

print(
    "One-Class SVM Accuracy    :",
    round(svm_accuracy * 100, 2),
    "%"
)

print("\nAnomaly detection experiment completed successfully.")

print("=" * 75)