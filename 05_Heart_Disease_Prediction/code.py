# ============================================================
# HEART DISEASE PREDICTION USING LOGISTIC REGRESSION
# ============================================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ------------------------------------------------------------
# 2. Load Dataset
# ------------------------------------------------------------

df = pd.read_csv("Heart_disease_cleveland_new.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

# ------------------------------------------------------------
# 3. Separate Features and Target
# ------------------------------------------------------------

X = df.drop("target", axis=1)
y = df["target"]

print("\nInput Features:")
print(X.columns.tolist())

print("\nTarget:")
print("target")

# ------------------------------------------------------------
# 4. Target Distribution
# ------------------------------------------------------------

target_counts = y.value_counts().sort_index()
target_percent = y.value_counts(normalize=True).sort_index() * 100

print("\nTarget Distribution:")
print(target_counts)

print("\nTarget Percentages:")
print(target_percent.round(2))

plt.figure(figsize=(6, 4))
target_counts.plot(kind="bar", color="steelblue")
plt.xticks(rotation=0)
plt.title("Target Distribution")
plt.xlabel("Heart Disease (0 = Absent, 1 = Present)")
plt.ylabel("Number of Patients")
plt.show()

# ------------------------------------------------------------
# 5. Define Numeric and Categorical Features
# ------------------------------------------------------------

# True numeric features
numeric_features = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]

# Coded categorical features
categorical_features = [
    "cp",
    "restecg",
    "slope",
    "thal"
]

# ------------------------------------------------------------
# 6. Preprocessing
# ------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# ------------------------------------------------------------
# 7. Train-Test Split
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ------------------------------------------------------------
# 8. Create Logistic Regression Pipeline
# ------------------------------------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)

# ------------------------------------------------------------
# 9. Train Model
# ------------------------------------------------------------

model.fit(X_train, y_train)

print("\nLogistic Regression model trained successfully.")

# ------------------------------------------------------------
# 10. Prediction
# ------------------------------------------------------------

y_pred = model.predict(X_test)

# ------------------------------------------------------------
# 11. Evaluation Metrics
# ------------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n================ MODEL PERFORMANCE ================")

print(f"Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision : {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall    : {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-Score  : {f1:.4f} ({f1*100:.2f}%)")

# ------------------------------------------------------------
# 12. Classification Report
# ------------------------------------------------------------

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Absent", "Present"]
    )
)

# ------------------------------------------------------------
# 13. Confusion Matrix
# ------------------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6, 5))

plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.colorbar()
plt.xticks(range(2), ["Absent", "Present"])
plt.yticks(range(2), ["Absent", "Present"])
threshold = cm.max() / 2
for row in range(cm.shape[0]):
    for col in range(cm.shape[1]):
        plt.text(
            col,
            row,
            cm[row, col],
            ha="center",
            va="center",
            color="white" if cm[row, col] > threshold else "black"
        )

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

# ------------------------------------------------------------
# 14. Interpret Model Coefficients
# ------------------------------------------------------------

# Get feature names after preprocessing
feature_names = model.named_steps["preprocessor"].get_feature_names_out()

coefficients = model.named_steps["classifier"].coef_[0]

coef_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

coef_df["Absolute_Coefficient"] = abs(coef_df["Coefficient"])

coef_df = coef_df.sort_values(
    by="Absolute_Coefficient",
    ascending=False
)

print("\n================ FEATURE COEFFICIENTS ================")
print(coef_df[["Feature", "Coefficient"]].to_string(index=False))

# ------------------------------------------------------------
# 15. Coefficient Plot
# ------------------------------------------------------------

plt.figure(figsize=(10, 8))

plot_df = coef_df.sort_values("Coefficient")

plt.barh(plot_df["Feature"], plot_df["Coefficient"], color="steelblue")

plt.axvline(0, color="black", linewidth=1)
plt.title("Logistic Regression Feature Coefficients")
plt.xlabel("Coefficient")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 16. Positive and Negative Features
# ------------------------------------------------------------

positive_features = coef_df[
    coef_df["Coefficient"] > 0
][["Feature", "Coefficient"]]

negative_features = coef_df[
    coef_df["Coefficient"] < 0
][["Feature", "Coefficient"]]

print("\nFeatures pushing prediction toward HEART DISEASE PRESENT:")
print(positive_features.to_string(index=False))

print("\nFeatures pushing prediction toward HEART DISEASE ABSENT:")
print(negative_features.to_string(index=False))

# ------------------------------------------------------------
# 17. Final Summary
# ------------------------------------------------------------

print("\n================ FINAL SUMMARY ================")

print(f"Accuracy  : {accuracy*100:.2f}%")
print(f"Precision : {precision*100:.2f}%")
print(f"Recall    : {recall*100:.2f}%")
print(f"F1-Score  : {f1*100:.2f}%")

print("\nMedical Interpretation:")
print(
    "When missing an actual heart-disease case is more costly "
    "than raising a false alarm, Recall is particularly important. "
    "Recall measures how many actual disease cases were correctly identified."
)