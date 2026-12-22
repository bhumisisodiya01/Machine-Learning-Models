# Fraud Detection Using Machine Learning

A binary classification experiment that identifies financial/e-commerce transactions as **legitimate** or **fraudulent** and compares Logistic Regression with Random Forest.

## Objective

Build and evaluate machine-learning models for transaction fraud detection using transaction, time, amount, location, device, channel, and item-related information. The experiment compares two classification techniques using Accuracy, Precision, Recall, F1-score, ROC-AUC, and confusion matrices.

## Dataset

The experiment uses `Dataset.csv`, a synthetic financial/e-commerce transaction dataset.

| Property | Details |
|---|---|
| Observations | 10,000 transactions |
| Columns | 12 |
| Target column | `is_fraud` |
| Target classes | `0` = Legitimate, `1` = Fraudulent |
| Feature types | Numerical, categorical, and date/time |

### Dataset attributes

| Column | Description |
|---|---|
| `transaction_id` | Unique transaction identifier |
| `user_id` | Unique user identifier |
| `timestamp` | Date and time of the transaction |
| `amount` | Transaction amount |
| `country` | Country associated with the transaction |
| `device` | Device used for the transaction |
| `channel` | Transaction channel, such as web, app, ads, email, or social |
| `hour` | Hour at which the transaction occurred |
| `dayofweek` | Day of the week of the transaction |
| `coupon_applied` | Indicates whether a coupon was applied |
| `num_items` | Number of items in the transaction |
| `is_fraud` | Target: `0` for legitimate and `1` for fraudulent |

## Data preprocessing

The script performs the following steps before model training:

1. **Load and inspect data:** Read `Dataset.csv` and inspect its shape, sample records, and missing values.
2. **Remove duplicates:** Drop duplicate transaction rows. The uploaded dataset contained no duplicate rows.
3. **Process timestamps:** Parse `timestamp` using the `%d-%m-%Y %H:%M` format and remove rows with invalid timestamps.
4. **Extract time features:** Create `transaction_month`, `transaction_day`, `transaction_weekday`, and `is_weekend`, then remove the original timestamp.
5. **Remove identifier columns:** Drop `transaction_id` and `user_id` from the model inputs.
6. **Separate features and target:** Use `is_fraud` as the target variable.
7. **Encode categorical features:** Apply One-Hot Encoding to `country`, `device`, and `channel` using `handle_unknown="ignore"`.
8. **Scale numerical features:** Apply `StandardScaler` to the numerical features.
9. **Split the data:** Use an 80/20 train/test split with `stratify=y` and `random_state=42`.
10. **Handle class imbalance:** Apply SMOTE inside the imbalanced-learn pipeline, so oversampling is performed on the training data during model fitting rather than on the held-out test data.

The dataset has no missing values, so the script does not perform missing-value imputation.

## Models used

### 1. Logistic Regression

A linear classification model that estimates the probability that a transaction belongs to the fraud class. It is configured with `max_iter=1000` and `random_state=42`.

### 2. Random Forest

An ensemble model that combines predictions from multiple decision trees and can learn nonlinear relationships. It is configured with 200 trees (`n_estimators=200`), `random_state=42`, and `n_jobs=-1`.

Both models use the same preprocessing and SMOTE pipeline to support a fair comparison.

## Evaluation metrics

- **Accuracy:** Fraction of all transactions classified correctly.
- **Precision:** Fraction of transactions predicted as fraud that are actually fraud.
- **Recall:** Fraction of actual fraud transactions correctly detected.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures how well the model separates the two classes across classification thresholds.
- **Confusion matrix:** Summarizes true negatives, false positives, false negatives, and true positives.

For fraud detection, accuracy should not be considered alone because legitimate transactions substantially outnumber fraudulent transactions.

## Results

The following metrics were reproduced by running the uploaded `code(4).py` script against the uploaded dataset with the same settings.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.7680 | **0.9315** |
| Precision | 0.1735 | **0.4091** |
| Recall | **0.6899** | 0.1395 |
| F1-score | **0.2773** | 0.2081 |
| ROC-AUC | **0.8028** | 0.7715 |

### Confusion matrices

Rows represent actual classes and columns represent predicted classes, in the order **Legitimate, Fraud**.

**Logistic Regression**

```text
                 Predicted
                 Legitimate  Fraud
Actual Legitimate    1447      424
       Fraud           40       89
```

**Random Forest**

```text
                 Predicted
                 Legitimate  Fraud
Actual Legitimate    1845       26
       Fraud          111       18
```

### Interpretation

- **Random Forest** achieved higher overall accuracy and precision, and produced fewer false positives.
- **Logistic Regression** achieved higher recall, F1-score, and ROC-AUC. It detected more of the fraud cases in the test set, although it also produced more false positives.
- The script selects the model with the higher F1-score. Under that criterion, **Logistic Regression is the selected model** in this run.
- The choice depends on the operational goal: missing fraudulent transactions (false negatives) and incorrectly flagging legitimate transactions (false positives) have different costs.

## Workflow

```text
Dataset.csv
    ↓
Data inspection and duplicate removal
    ↓
Timestamp parsing and feature extraction
    ↓
Remove transaction_id and user_id
    ↓
Separate features and target
    ↓
Stratified train/test split (80/20)
    ↓
One-Hot Encoding + StandardScaler
    ↓
SMOTE on training data
    ↓
Logistic Regression and Random Forest
    ↓
Evaluation and model comparison
    ↓
Confusion matrices and performance graph
```

## Requirements

- Python 3.x
- pandas
- numpy
- matplotlib
- scikit-learn
- imbalanced-learn

Install the required packages:

```bash
pip install pandas numpy matplotlib scikit-learn imbalanced-learn
```

## How to run

Keep the dataset and Python script in the same folder. The script reads a file named exactly `Dataset.csv`.

```text
03_Fraud_Detection/
├── README.md
├── Dataset.csv
└── fraud_detection.py
```

Run the experiment:

```bash
python fraud_detection.py
```

The script prints the dataset checks, fraud distribution, model metrics, classification reports, comparison table, and confusion matrices. It also displays a fraud-distribution chart, two confusion-matrix plots, and a model-performance comparison chart.

## Notes and limitations

- The uploaded dataset is synthetic; performance on it does not establish performance on real banking or payment data.
- The fraud class is the minority class (6.43% of the supplied dataset), so accuracy alone can be misleading.
- SMOTE is applied within each model's training pipeline. The test set remains separate for evaluation.
- The metrics above are specific to this dataset, train/test split, preprocessing, and model parameters. They may differ if the data or settings change.
- The code trains models and evaluates them but does not save fitted model files.

## Conclusion

This experiment implemented a fraud-detection classification workflow using Logistic Regression and Random Forest. After cleaning the transaction data, extracting timestamp features, encoding categorical variables, scaling numerical variables, and applying SMOTE to the training data, both models were evaluated using multiple metrics. Random Forest achieved higher accuracy and precision, while Logistic Regression achieved higher recall, F1-score, and ROC-AUC. Based on the F1-score comparison implemented in the script, Logistic Regression was selected for this run.
