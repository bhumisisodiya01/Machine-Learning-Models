# Experiment 6: Industrial Energy Consumption Prediction using Regression and Feature Selection

## Overview

This experiment focuses on predicting industrial energy consumption
using Machine Learning regression techniques. The objective is to build
regression models, apply feature selection, compare model performance,
and identify the most influential variables affecting energy
consumption.

The **Steel Industry Energy Consumption Dataset** is used to predict
electricity consumption (`Usage_kWh`) based on electrical parameters,
CO₂ emissions, and operational characteristics.

## Objectives

-   Predict industrial energy consumption using regression models.
-   Perform data preprocessing and feature transformation.
-   Apply SelectKBest for selecting the most relevant features.
-   Compare Linear Regression and Random Forest Regression.
-   Evaluate models using standard regression metrics.
-   Identify important features using feature importance.
-   Analyze prediction errors using actual vs. predicted and residual
    plots.

## Dataset Description

**Dataset:** Steel Industry Energy Consumption Dataset\
**Source:** UCI Machine Learning Repository

  Property                 Details
  ------------------------ --------------------------
  Total Records            35,040
  Total Columns            11
  Date Range               January -- December 2018
  Sampling Interval        15 minutes
  Target Variable          `Usage_kWh`
  Numerical Predictors     6
  Categorical Predictors   3
  Training Data            80% (28,032 records)
  Testing Data             20% (7,008 records)

### Important Features

**Numerical Features** - `Lagging_Current_Reactive.Power_kVarh` -
`Leading_Current_Reactive_Power_kVarh` - `CO2(tCO2)` -
`Lagging_Current_Power_Factor` - `Leading_Current_Power_Factor` - `NSM`

**Categorical Features** - `WeekStatus` - `Day_of_week` - `Load_Type`

**Target Variable:** `Usage_kWh` -- industrial electrical energy
consumption in kWh.

## Methodology

### 1. Data Loading and Exploration

-   Loaded the dataset using Pandas.
-   Examined the dataset shape, column names, data types, and sample
    records.
-   Checked for missing values and duplicate records.

### 2. Data Preprocessing

-   Removed the date column before model training.
-   Applied `StandardScaler` to numerical features.
-   Applied One-Hot Encoding to categorical features.
-   Converted the predictors into 18 transformed features.
-   The supplied dataset contained no missing values or duplicate rows.

### 3. Train-Test Split

-   Divided the dataset into 80% training and 20% testing data.
-   Used `random_state=42` for reproducibility.

### 4. Baseline Model -- Linear Regression

-   Trained a Linear Regression model using all preprocessed features.
-   Generated predictions and evaluated baseline performance.

### 5. Feature Selection -- SelectKBest

-   Applied `SelectKBest` with `f_regression`.
-   Selected the top 7 features based on their statistical relationship
    with the target variable.
-   Trained regression models using the selected features.

### 6. Random Forest Regression

-   Implemented Random Forest Regressor to capture nonlinear
    relationships.
-   Used 100 trees with no maximum depth restriction.
-   Compared its performance with Linear Regression.

### 7. Model Comparison

Four model configurations were evaluated:

1.  Linear Regression
2.  Linear Regression + SelectKBest
3.  Random Forest Regression
4.  Random Forest + SelectKBest

### 8. Visualization and Error Analysis

Generated the following visualizations: - Top 10 Important Features -
Actual vs. Predicted Energy Consumption - Residual / Error Plot

## Algorithms and Techniques Used

  Algorithm / Technique     Purpose
  ------------------------- ------------------------------------
  Linear Regression         Baseline regression model
  Random Forest Regressor   Nonlinear regression
  SelectKBest               Statistical feature selection
  F-Regression              Feature scoring
  StandardScaler            Numerical feature scaling
  One-Hot Encoding          Categorical feature transformation

## Model Evaluation Metrics

-   **MAE (Mean Absolute Error):** Average absolute difference between
    actual and predicted values.
-   **MSE (Mean Squared Error):** Average squared prediction error.
-   **RMSE (Root Mean Squared Error):** Prediction error expressed in
    the target variable's unit.
-   **R² Score:** Measures how well the model explains variation in
    energy consumption.

## Results and Performance Comparison

  ---------------------------------------------------------------------------
  Model                      MAE            MSE           RMSE       R² Score
  --------------- -------------- -------------- -------------- --------------
  Linear                2.533774      17.842279       4.224012       0.984304
  Regression                                                   

  Linear                2.527377      17.850272       4.224958       0.984297
  Regression +                                                 
  SelectKBest                                                  

  Random Forest         0.342052       1.118474       1.057580       0.999016

  **Random          **0.260974**   **0.661351**   **0.813235**   **0.999418**
  Forest +                                                     
  SelectKBest**                                                
  ---------------------------------------------------------------------------

### Best Performing Model

**Random Forest + SelectKBest**

-   MAE: 0.260974
-   MSE: 0.661351
-   RMSE: 0.813235
-   R² Score: 0.999418 (approximately 99.942%)

This configuration achieved the lowest prediction errors and the highest
R² score among the four evaluated models.

## Feature Selection and Importance

The seven features selected using SelectKBest were:

1.  `CO2(tCO2)`
2.  `Lagging_Current_Reactive.Power_kVarh`
3.  `Load_Type_Light_Load`
4.  `Load_Type_Maximum_Load`
5.  `Lagging_Current_Power_Factor`
6.  `Leading_Current_Power_Factor`
7.  `Leading_Current_Reactive_Power_kVarh`

### Important Observation

`CO2(tCO2)` was the most influential feature in the Random Forest
feature-importance analysis, contributing approximately **97.56%** of
the reported importance. It also had a strong positive correlation with
`Usage_kWh` (approximately 0.9882).

## Conclusion

This experiment demonstrates the application of regression algorithms
and feature selection techniques for industrial energy consumption
prediction.

Among the four evaluated configurations, Random Forest combined with
SelectKBest achieved the best performance, with an R² score of 0.999418.
The experiment also demonstrates how feature selection can reduce the
number of input variables while maintaining or improving predictive
performance.

## Technologies and Libraries Used

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Scikit-learn

## How to Run

### 1. Clone the repository

``` bash
git clone <repository-url>
```

### 2. Navigate to the experiment folder

``` bash
cd Experiment-6
```

### 3. Install the required libraries

``` bash
pip install pandas numpy matplotlib scikit-learn
```

### 4. Place the dataset in the same directory as the Python script

Ensure the dataset is named:

``` text
Steel_industry_data.csv
```

### 5. Run the Python script

``` bash
python code.py
```

The program trains the regression models, displays evaluation metrics,
compares model performance, identifies important features, and generates
visualization plots.

## Repository Structure

``` text
Experiment-6/
│
├── README.md
├── code.py
└── Steel_industry_data.csv
```

------------------------------------------------------------------------

**Experiment:** 6 -- Industrial Energy Consumption Prediction\
**Domain:** Machine Learning -- Regression and Feature Selection
