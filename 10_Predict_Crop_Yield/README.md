# Crop Yield Prediction Using Machine Learning

## 📌 Project Overview

This project develops and compares two machine learning regression models — **Decision Tree Regression** and **Random Forest Regression** — to predict crop yield using agricultural, soil, weather, and farming-related factors.

The dataset contains agricultural records from India. The models learn relationships between input features such as crop type, region, rainfall, humidity, soil nutrients, fertilizer usage, and the target variable, **Yield (kg/ha)**.

The experiment evaluates both models on later-year records using MAE, MSE, RMSE, and R² score. It also identifies the most influential input features using Random Forest feature importance.

## 🎯 Objectives

- Predict crop yield using multiple agricultural factors.
- Preprocess numerical and categorical features.
- Train Decision Tree and Random Forest regression models.
- Compare model performance using regression evaluation metrics.
- Identify important features influencing model predictions.
- Evaluate generalization on records from later years using a chronological split.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing, regression models, and evaluation |
| Matplotlib | Feature-importance visualization |

## 📂 Project Structure

```text
Crop-Yield-Prediction/
│
├── crop_yield_comparison.py
├── crop_yield_dataset.csv
├── crop_yield_predictions.csv
├── model_comparison_results.csv
├── random_forest_feature_importance.png
├── README.md
└── requirements.txt
```

The three CSV/output files and the feature-importance image are generated when the Python script runs. Keep the dataset CSV in the same folder as the script.

## 📊 Dataset Description

The Crop Yield Prediction Dataset contains **198,369 records** and **14 input features**.

| Attribute | Type | Description |
|---|---|---|
| Year | Numerical | Year of the agricultural record |
| Temperature | Numerical | Weather temperature |
| Rainfall | Numerical | Rainfall amount |
| Humidity | Numerical | Atmospheric humidity |
| pH | Numerical | Soil acidity or alkalinity |
| Nitrogen | Numerical | Nitrogen content in soil |
| Phosphorus | Numerical | Phosphorus content in soil |
| Potassium | Numerical | Potassium content in soil |
| Fertilizer | Numerical | Fertilizer usage |
| Pesticide | Numerical | Pesticide usage |
| Region | Categorical | Agricultural region |
| Crop | Categorical | Crop type |
| Season | Categorical | Growing season |
| Soil Type | Categorical | Type of soil |

**Target variable:** `Yield` — crop yield measured in kg/ha.

Dataset summary:

- Total records used: 198,369
- Input features: 14
- Numerical features: 10
- Categorical features: 4
- Training records: 156,232 (years before 2007)
- Testing records: 42,137 (2007 onward)

## ⚙️ Methodology

### 1. Data Loading and Validation

- Loaded the dataset using Pandas.
- Removed extra spaces from column names.
- Checked that the target column `Yield` and the `Year` column were available.
- Converted `Yield` and `Year` to numeric values.
- Removed rows with missing or invalid target values or years.

### 2. Data Preprocessing

A separate preprocessing pipeline was created and fitted as part of each model pipeline.

- **Numerical features:** Missing values were filled using the median.
- **Categorical features:** Missing values were filled using the most frequent value.
- **One-Hot Encoding:** Categorical variables were converted into numerical columns.
- Unknown categories in test data were handled using `handle_unknown="ignore"`.

Feature scaling was not required because the models are tree-based.

### 3. Chronological Train-Test Split

The data was divided using distinct years in chronological order rather than randomly shuffling individual records.

- **Training:** Records from years before 2007 — 156,232 records.
- **Testing:** Records from 2007 onward — 42,137 records.

This approach evaluates the models on later-year records and helps avoid mixing future records into the training set.

### 4. Model Training

Both models were trained using the same training and testing data.

**Decision Tree Regression**

A Decision Tree learns a set of feature-based conditions and predicts a numerical value at each terminal leaf.

Configuration:
- Maximum depth: 20
- Minimum samples per leaf: 2
- Random state: 42

**Random Forest Regression**

Random Forest is an ensemble learning method that trains multiple decision trees on different bootstrap samples and averages their predictions.

Configuration:
- Number of trees: 100
- Maximum depth: 20
- Minimum samples per leaf: 2
- Random state: 42
- Number of jobs: -1 (use available processors)

### 5. Model Evaluation

The models were evaluated using the following metrics:

| Metric | Meaning | Better result |
|---|---|---|
| MAE | Mean Absolute Error | Lower |
| MSE | Mean Squared Error | Lower |
| RMSE | Root Mean Squared Error | Lower |
| R² | Coefficient of Determination | Higher |

## 📈 Model Performance Comparison

The following results were obtained on the test dataset:

| Model | MAE | MSE | RMSE | Test R² | Train R² |
|---|---:|---:|---:|---:|---:|
| Random Forest | 459.117 | 759124.397 | 871.277 | 0.7354 | 0.9566 |
| Decision Tree | 520.002 | 1019983.992 | 1009.943 | 0.6445 | 0.9533 |

**Best-performing model: Random Forest Regression**

Random Forest achieved lower MAE, MSE, and RMSE, along with a higher test R² score than Decision Tree.

The difference between training and testing R² indicates a generalization gap for both models. The gap is smaller for Random Forest:

- Random Forest: Train R² = 0.9566; Test R² = 0.7354.
- Decision Tree: Train R² = 0.9533; Test R² = 0.6445.

## 🌱 Random Forest Feature Importance

The experiment generates a horizontal bar chart showing the ten most important input features identified by the Random Forest model.

The displayed ranking shows:

1. Crop_Sugarcane
2. Humidity
3. Potassium
4. Fertilizer
5. Nitrogen
6. Temperature
7. pH
8. Rainfall
9. Crop_Wheat
10. Crop_Rice

Crop_Sugarcane has the highest feature importance in the generated plot, followed by Humidity.

**Note:** Feature importance describes the contribution of features to the model's predictions. It does not establish that a feature causes a change in crop yield.

## 🔄 Project Workflow

```text
Crop Yield Dataset
        |
        v
 Data Loading and Validation
        |
        v
 Data Preprocessing
 (Imputation and One-Hot Encoding)
        |
        v
 Chronological Train-Test Split
        |
        v
  +-------------------------+
  |                         |
  v                         v
Decision Tree           Random Forest
Regression              Regression
  |                         |
  +------------+------------+
               |
               v
       Model Predictions
               |
               v
     Evaluation Metrics
   (MAE, MSE, RMSE, R²)
               |
               v
      Model Comparison
               |
               v
 Random Forest Feature Importance
               |
               v
       Save Output Files
```

## 📦 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd Crop-Yield-Prediction
```

### Step 2: Install Dependencies

```bash
pip install numpy pandas scikit-learn matplotlib
```

Or install from the requirements file:

```bash
pip install -r requirements.txt
```

### Step 3: Place the Dataset

Make sure `crop_yield_dataset.csv` is in the same directory as the Python script.

### Step 4: Run the Program

```bash
python crop_yield_comparison.py
```

The script trains both models, prints their test-set performance, and generates the output files.

## 📁 Generated Outputs

| File | Description |
|---|---|
| `model_comparison_results.csv` | Evaluation metrics for both models |
| `crop_yield_predictions.csv` | Actual yield and predictions from both models for test records |
| `random_forest_feature_importance.png` | Top 10 Random Forest feature-importance plot |

## 🚀 Future Scope

- Tune model hyperparameters to improve prediction performance.
- Explore additional ensemble regression algorithms.
- Perform further error analysis across crops, regions, and seasons.
- Investigate feature importance using additional interpretation methods.
- Integrate the trained model into an interactive crop-yield prediction application.
- Evaluate model performance on newer agricultural data.

## ✅ Conclusion

The experiment successfully trained and compared Decision Tree Regression and Random Forest Regression for crop yield prediction. Both models used the same preprocessing pipeline and chronological train-test split.

Based on the test results, **Random Forest performed better**, achieving an MAE of 459.117, RMSE of 871.277, and test R² of 0.7354. Its feature-importance analysis identified Crop_Sugarcane as the most important feature among the displayed top ten.

## 👩‍💻 Author

**Bhumi Sisodiya**  
B.Tech CSE — 2nd Year  
Batch: 3 (Core)
