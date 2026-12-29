# Machine Learning Models

A collection of ten hands-on machine learning experiments covering data preprocessing, anomaly detection, imbalanced classification, image classification, regression, and sales and demand forecasting. Project folders contain the code and, where available, notes on approach, results and limitations.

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

## 04 — Pneumonia Detection with CNN
`04_Pneumonia_CNN/`
Binary pneumonia vs. normal classification of chest X-ray images (Kaggle chest-xray-pneumonia dataset, train/test folders). A TensorFlow/Keras CNN built from scratch: three Conv2D + MaxPooling blocks (32/64/128 filters) on 150×150 RGB inputs with pixel rescaling, a 128-unit dense layer, dropout 0.5 and a sigmoid output, trained with Adam for 15 epochs (20% of the training folder held out for validation). Evaluated on the test folder with accuracy, loss, a confusion matrix and a classification report.

## 05 — Heart Disease Prediction
`05_Heart_Disease_Prediction/`
Predicting heart disease (`target`) from 9 clinical features (age, resting blood pressure, cholesterol, maximum heart rate, ST depression, sex, chest pain type, exercise-induced angina and slope), with median/mode imputation, scaling and one-hot encoding inside scikit-learn pipelines. Compares Logistic Regression, Random Forest, Gradient Boosting, XGBoost and a soft-voting ensemble of Logistic Regression + Random Forest + XGBoost on a stratified 80/20 split, evaluated with accuracy, precision, recall, F1 and ROC-AUC.

## 06 — Industrial Energy Regression & Feature Selection
`06_Industrial_Energy_Regression_Feature_Selection/`
Predicting industrial energy consumption (kWh) from operating data (machine, shift, temperature, pressure, vibration, humidity, production units, downtime and calendar features). Compares Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Gradient Boosting, SVR, KNN and XGBoost, plus three feature-selection methods (SelectKBest, RFE and Lasso-based selection, each evaluated with Random Forest), on an 80/20 split using MAE, RMSE and R². XGBoost performed best (R² = 0.9646), ahead of Gradient Boosting (0.9617) and Random Forest (0.9607); RFE kept R² = 0.9605 with only 10 features, while the linear models reached only R² ≈ 0.26.

## 07 — Sales Forecasting with ARIMA
`07_Sales_Forecasting_ARIMA/`
Forecasting daily total sales from the Superstore dataset (orders aggregated by order date, missing days filled with 0). Checks stationarity with an Augmented Dickey-Fuller test and ACF/PACF plots, then fits an ARIMA(5,1,0) model and compares it against naive and 7-day moving-average baselines on the last 30 days, evaluated with RMSE, MAE and MAPE. A further 30-day forecast is produced from a model refit on the full series.

## 08 — Store Sales Demand Forecasting
`08_Demand_Forecasting/`
Forecasting daily sales for each store × product-family combination in Kaggle's Store Sales (Corporación Favorita) dataset — 54 stores, 33 families, 1,782 series. A LightGBM regressor trained on log-transformed sales with lag features (7–56 days), rolling means/stds, calendar, promotion, oil-price, transaction and store features, validated on the last 16 days of training data and forecast recursively over the 16-day test horizon. Validation RMSLE 0.4136 vs. 0.5271 for a naive lag-7 baseline (~21.5% improvement); MAE 86.65, RMSE 288.06.

## 09 — Dynamic Pricing
`09_Dynamic_Pricing/`
Predicting units sold from retail store inventory data to support pricing and inventory decisions. A LightGBM Poisson regressor uses price, competitor price and their difference, discount, promotion, calendar features, per product-store sales lag 1, lag 7 and 7-day average sales, inventory level, and category, region, weather and seasonality, with a monotonic constraint on price. Data is split chronologically 70/15/15 into train/validation/test, and the model is evaluated with MAE and RMSE against a 7-day average baseline, with the top eight feature importances reported. Automatic price selection is not yet implemented.

## 10 — Crop Yield Prediction
`10_Predict_Crop_Yield/`
Compares a Decision Tree and a Random Forest for predicting crop yield (`Yield_kg_per_ha`) from the crop, state, season, year and other columns in `crop_yield.csv`. The pipeline imputes missing values (median for numeric features, most frequent for categorical ones), one-hot encodes categorical features, and uses a chronological split by year — roughly the earliest 80% of years for training and the latest years for testing — evaluating MAE, MSE, RMSE and R². In the saved results, Random Forest performed better on the held-out later years (MAE 459.12, RMSE 871.28, test R² 0.735) than the Decision Tree (MAE 520.00, RMSE 1009.94, test R² 0.644); both models' training R² values (about 0.95) are much higher than their test R², so generalisation to later years is considerably weaker.

## Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- imbalanced-learn (SMOTE)
- Matplotlib
- Seaborn
- TensorFlow / Keras
- LightGBM
- statsmodels
