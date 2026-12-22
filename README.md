# Machine Learning Models

A collection of three hands-on machine learning projects covering data preprocessing, unsupervised anomaly detection, and imbalanced classification. Each project folder contains its own detailed README with approach, results, limitations and how to run it.

## 01 — Air Quality Data Preprocessing

`01_Air_Quality_Data_Preprocessing/`

Cleans and prepares the AirQualityUCI dataset (hourly sensor readings, March 2004–February 2005) for downstream modelling: parsing the semicolon-delimited file, converting `-200` sentinel values to missing values, dropping mostly-empty columns, median imputation, IQR-based outlier clipping, datetime feature extraction (hour, day, month, weekday, weekend), and StandardScaler scaling. The folder README documents the missingness before and after cleaning and notes known limitations of the approach.

**Files:** `air_quality_preprocessing.py` (preprocessing pipeline), `README.md` (detailed project notes)

## 02 — Anomaly Detection

`02_Anomaly_Detection/`

Unsupervised anomaly detection on the same AirQualityUCI sensor data, comparing Isolation Forest, Local Outlier Factor and One-Class SVM. The pipeline handles missing values, engineers cyclical time features, scales features, and compares the models by agreement between methods and anomaly rates across hours of the day; results and caveats are documented in the folder README.

**Files:** `code.py` (modelling pipeline), `requirements.txt`, `README.md` (approach, results and limitations)

## 03 — Fraud Detection

`03_Fraud_Detection/`

Credit-card fraud classification on the Kaggle Credit Card Fraud dataset (284,807 transactions, 492 fraud cases). Logistic Regression, Random Forest and XGBoost are compared using SMOTE for class imbalance, with evaluation focused on fraud-class precision, recall, F1-score and ROC-AUC rather than overall accuracy; the folder README reports the comparison and its limitations.

**Files:** `code.py` (modelling pipeline), `requirements.txt`, `README.md` (approach, results and limitations)

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- imbalanced-learn (SMOTE)
- Matplotlib
- Seaborn
