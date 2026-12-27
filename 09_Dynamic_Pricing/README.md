# Dynamic Pricing Using Machine Learning

## 📌 Project Overview

This project implements a **Machine Learning-based Dynamic Pricing and Retail Demand Forecasting System** using LightGBM.

Dynamic pricing is a strategy in which product prices are adjusted according to changing market conditions such as customer demand, inventory levels, competitor pricing, discounts, promotions, and seasonal trends.

The project uses historical retail store inventory data to predict the expected number of units sold. A LightGBM regression model learns patterns between product prices and sales demand, helping retailers make more informed pricing and inventory decisions.

## 🎯 Objectives

- Analyze historical retail sales and inventory data.
- Clean and preprocess the dataset.
- Perform feature engineering to identify demand-related patterns.
- Predict product demand using LightGBM.
- Evaluate model performance using MAE and RMSE.
- Compare ML predictions with a 7-day average baseline.
- Identify important features influencing sales demand.
- Support data-driven retail pricing decisions.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| LightGBM | Demand prediction |
| Scikit-learn | Model evaluation |

## 📂 Project Structure

```text
Dynamic-Pricing-ML/
│
├── dynamic_pricing_retail_inventory.py
├── retail_store_inventory.csv
├── README.md
└── requirements.txt
```

## 📊 Dataset Description

The project uses a retail store inventory dataset containing historical information about products, stores, sales, pricing, and market conditions.

**Important dataset attributes:**

- Date
- Store ID
- Product ID
- Category
- Region
- Inventory Level
- Units Sold
- Units Ordered
- Demand Forecast
- Price
- Discount
- Weather Condition
- Holiday/Promotion
- Competitor Pricing
- Seasonality

**Target Variable:** `units_sold`

The model predicts the number of units sold using historical sales and relevant pricing, inventory, and market information.

## ⚙️ Methodology

### 1. Data Loading and Preprocessing

- Loaded the retail inventory dataset using Pandas.
- Renamed columns for consistency.
- Converted date columns into datetime format.
- Converted numerical columns into appropriate data types.
- Checked and removed duplicate product-store-date records.
- Handled missing values in required columns.
- Removed invalid records, including negative sales and inventory values and non-positive prices.

### 2. Feature Engineering

Created additional features to improve demand prediction:

| Feature | Description |
|---|---|
| Month | Month extracted from the date |
| Day of Week | Day of the week |
| Is Weekend | Identifies weekends |
| Price Difference | Difference between selling and competitor prices |
| Sales Lag 1 | Previous record's sales |
| Sales Lag 7 | Sales from seven records earlier |
| Sales Average 7 | Average sales over the previous seven records |
| Stock Cover Days | Estimated number of days inventory can last |

Lag features were calculated separately for each product and store to maintain correct sales history.

### 3. Chronological Data Splitting

The dataset was divided according to date:

- **70% Training Data**
- **15% Validation Data**
- **15% Testing Data**

A chronological split was used instead of random shuffling to ensure that future records do not influence model training.

### 4. Model Development – LightGBM

LightGBM (Light Gradient Boosting Machine) is a gradient boosting framework that combines multiple decision trees to make predictions.

The model was configured with:

- Objective: Poisson Regression
- Number of Estimators: 1000
- Learning Rate: 0.05
- Number of Leaves: 31
- Minimum Child Samples: 30
- Random State: 42
- Early Stopping: 50 rounds

A monotonic constraint was applied to the selling price feature to constrain the model's predicted demand relationship as price increases.

### 5. Model Evaluation

The trained model was evaluated using two metrics:

**Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted sales.

**Root Mean Squared Error (RMSE):** Measures prediction errors while giving greater weight to larger errors.

The LightGBM model was also compared against a simple baseline that predicts sales using the previous seven-day average.

### 6. Feature Importance

Feature importance was calculated to identify the variables that contributed most to the model's predictions.

The top eight important features are displayed by the program.

## 🔄 Project Workflow

```text
Retail Inventory Dataset
          |
          v
    Data Loading
          |
          v
  Data Preprocessing
          |
          v
   Feature Engineering
          |
          v
 Chronological Data Split
          |
          v
    LightGBM Training
          |
          v
    Demand Prediction
          |
          v
   Model Evaluation
          |
          v
 Baseline Comparison
          |
          v
   Feature Importance
```

## 📦 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd Dynamic-Pricing-ML
```

### Step 2: Install Dependencies

```bash
pip install numpy pandas lightgbm scikit-learn
```

Alternatively:

```bash
pip install -r requirements.txt
```

### Step 3: Prepare the Dataset

Place `retail_store_inventory.csv` in the same directory as the Python script.

### Step 4: Run the Program

```bash
python dynamic_pricing_retail_inventory.py
```

The program displays:

- Dataset information and cleaning statistics.
- Feature engineering summary.
- Chronological train, validation, and test split.
- LightGBM training progress.
- Test-set MAE and RMSE.
- Seven-day average baseline comparison.
- Top eight feature importance scores.

## 📈 Expected Outcomes

After execution, the system provides:

1. A cleaned retail inventory dataset.
2. Engineered features based on historical sales and pricing.
3. A trained LightGBM demand prediction model.
4. Model evaluation using MAE and RMSE.
5. Comparison against a seven-day average baseline.
6. Feature importance analysis.

## 🌟 Applications

- Retail price optimization.
- Inventory management.
- Sales demand forecasting.
- Competitor price analysis.
- Seasonal demand planning.
- Data-driven retail decision-making.

## 🚀 Future Scope

- Develop a pricing optimization module that evaluates multiple candidate prices.
- Calculate expected revenue and gross profit for each price.
- Integrate real-time inventory and competitor pricing information.
- Develop an interactive Streamlit dashboard.
- Introduce automated model retraining using new sales data.
- Add business constraints such as minimum and maximum selling prices.

**Note:** The current implementation focuses on demand forecasting and model evaluation. Automatic price selection and deployment of recommended prices are not yet implemented.

## 👩‍💻 Author

**Bhumi Sisodiya**

Machine Learning Experiment – Dynamic Pricing Using Machine Learning
