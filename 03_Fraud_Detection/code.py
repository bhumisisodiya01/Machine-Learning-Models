# ============================================================
# FRAUD DETECTION USING MACHINE LEARNING
# Logistic Regression vs Random Forest
# ============================================================
# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv("Dataset.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())


# ============================================================
# 3. DATA CLEANING
# ============================================================

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

print("\nShape after removing duplicates:")
print(df.shape)


# ============================================================
# 4. CONVERT TIMESTAMP
# ============================================================

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    format="%d-%m-%Y %H:%M",
    errors="coerce"
)

# Remove rows with invalid timestamps
df = df.dropna(subset=["timestamp"])


# ============================================================
# 5. EXTRACT USEFUL TIMESTAMP FEATURES
# ============================================================

df["transaction_month"] = df["timestamp"].dt.month

df["transaction_day"] = df["timestamp"].dt.day

df["transaction_weekday"] = df["timestamp"].dt.weekday

df["is_weekend"] = (
    df["transaction_weekday"] >= 5
).astype(int)

# Remove original timestamp
df.drop("timestamp", axis=1, inplace=True)


# ============================================================
# 6. REMOVE ID COLUMNS
# ============================================================

df.drop(
    ["transaction_id", "user_id"],
    axis=1,
    inplace=True
)


# ============================================================
# 7. CHECK FRAUD DISTRIBUTION
# ============================================================

print("\nFraud Distribution:")
print(df["is_fraud"].value_counts())

print("\nFraud Percentage:")
print(
    df["is_fraud"]
    .value_counts(normalize=True) * 100
)


# Plot fraud distribution

df["is_fraud"].value_counts().plot(
    kind="bar"
)

plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Class")
plt.ylabel("Number of Transactions")
plt.xticks(
    [0, 1],
    ["Legitimate", "Fraud"],
    rotation=0
)

plt.show()


# ============================================================
# 8. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop("is_fraud", axis=1)

y = df["is_fraud"]


# ============================================================
# 9. DEFINE CATEGORICAL AND NUMERICAL FEATURES
# ============================================================

categorical_features = [
    "country",
    "device",
    "channel"
]

numerical_features = [
    "amount",
    "hour",
    "dayofweek",
    "coupon_applied",
    "num_items",
    "transaction_month",
    "transaction_day",
    "transaction_weekday",
    "is_weekend"
]


# ============================================================
# 10. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# ============================================================
# 11. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[

        # Numerical features
        (
            "num",
            StandardScaler(),
            numerical_features
        ),

        # Categorical features
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)


# ============================================================
# 12. LOGISTIC REGRESSION MODEL
# ============================================================

logistic_model = ImbPipeline(
    steps=[

        ("preprocessor", preprocessor),

        # Handle class imbalance
        ("smote", SMOTE(random_state=42)),

        # Logistic Regression
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ]
)


# Train model

logistic_model.fit(
    X_train,
    y_train
)


# Predictions

y_pred_lr = logistic_model.predict(X_test)

y_prob_lr = logistic_model.predict_proba(
    X_test
)[:, 1]


# ============================================================
# 13. RANDOM FOREST MODEL
# ============================================================

random_forest_model = ImbPipeline(
    steps=[

        ("preprocessor", preprocessor),

        # Handle class imbalance
        ("smote", SMOTE(random_state=42)),

        # Random Forest
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# Train model

random_forest_model.fit(
    X_train,
    y_train
)


# Predictions

y_pred_rf = random_forest_model.predict(
    X_test
)

y_prob_rf = random_forest_model.predict_proba(
    X_test
)[:, 1]


# ============================================================
# 14. EVALUATION FUNCTION
# ============================================================

def evaluate_model(name, y_test, y_pred, y_prob):

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_prob
    )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(roc_auc, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[
                "Legitimate",
                "Fraud"
            ],
            zero_division=0
        )
    )

    return [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ]


# ============================================================
# 15. EVALUATE LOGISTIC REGRESSION
# ============================================================

lr_results = evaluate_model(
    "LOGISTIC REGRESSION",
    y_test,
    y_pred_lr,
    y_prob_lr
)


# ============================================================
# 16. EVALUATE RANDOM FOREST
# ============================================================

rf_results = evaluate_model(
    "RANDOM FOREST",
    y_test,
    y_pred_rf,
    y_prob_rf
)


# ============================================================
# 17. MODEL COMPARISON TABLE
# ============================================================

comparison = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],

    "Logistic Regression": lr_results,

    "Random Forest": rf_results
})


print("\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(
    comparison.to_string(
        index=False
    )
)


# ============================================================
# 18. CONFUSION MATRIX - LOGISTIC REGRESSION
# ============================================================

cm_lr = confusion_matrix(
    y_test,
    y_pred_lr
)

print("\nLogistic Regression Confusion Matrix:")
print(cm_lr)

ConfusionMatrixDisplay(
    confusion_matrix=cm_lr,
    display_labels=[
        "Legitimate",
        "Fraud"
    ]
).plot()

plt.title(
    "Confusion Matrix - Logistic Regression"
)

plt.show()


# ============================================================
# 19. CONFUSION MATRIX - RANDOM FOREST
# ============================================================

cm_rf = confusion_matrix(
    y_test,
    y_pred_rf
)

print("\nRandom Forest Confusion Matrix:")
print(cm_rf)

ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=[
        "Legitimate",
        "Fraud"
    ]
).plot()

plt.title(
    "Confusion Matrix - Random Forest"
)

plt.show()


# ============================================================
# 20. PERFORMANCE COMPARISON GRAPH
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

x = np.arange(len(metrics))

width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    lr_results,
    width,
    label="Logistic Regression"
)

plt.bar(
    x + width / 2,
    rf_results,
    width,
    label="Random Forest"
)

plt.xlabel("Metrics")

plt.ylabel("Score")

plt.title(
    "Logistic Regression vs Random Forest"
)

plt.xticks(
    x,
    metrics
)

plt.ylim(0, 1.1)

plt.legend()

plt.tight_layout()

plt.show()


# ============================================================
# 21. FIND BEST MODEL
# ============================================================

# Compare F1 scores

if rf_results[3] > lr_results[3]:

    print(
        "\nBest Model: Random Forest"
    )

else:

    print(
        "\nBest Model: Logistic Regression"
    )