# Air Quality Dataset – Data Preprocessing

This project performs data cleaning and preprocessing on the **AirQualityUCI** dataset using Python. The experiment covers missing-value handling, date/time feature extraction, categorical-feature detection, outlier treatment, and feature scaling.

## Objective

Prepare raw air-quality sensor data for further data analysis and machine-learning workflows by handling missing and duplicate records, converting date/time fields into numerical features, treating extreme values, and standardizing numerical columns.

## Dataset

The supplied dataset contains hourly measurements from a gas multisensor device deployed in an Italian city (Milan), together with reference pollutant concentrations and environmental measurements.

| Item | Details |
|---|---|
| Input file | `AirQualityUCI.csv` |
| Rows in supplied raw file | 9,471 |
| Original columns | 17, including 2 completely empty columns |
| Useful original columns | 15 |
| Data frequency | Approximately hourly |
| Measurements | Pollutant concentrations, sensor responses, temperature, and humidity |

### Main attributes

- **Date, Time** – measurement date and time.
- **CO(GT), NMHC(GT), C6H6(GT), NOx(GT), NO2(GT)** – reference pollutant measurements.
- **PT08.S1(CO), PT08.S2(NMHC), PT08.S3(NOx), PT08.S4(NO2), PT08.S5(O3)** – gas sensor responses.
- **T, RH, AH** – air temperature, relative humidity, and absolute humidity.

## Preprocessing workflow

1. **Load the data:** Read the semicolon-separated CSV and interpret comma decimal separators.
2. **Remove empty columns:** Drop columns that contain no values (`Unnamed: 15` and `Unnamed: 16`).
3. **Handle missing-value markers:** Replace `-200` with `NaN`, as `-200` is used in this dataset to indicate missing sensor readings.
4. **Remove duplicates:** Identify and remove duplicate rows.
5. **Process date and time:** Convert `Date` and `Time` to datetime values and derive `Year`, `Month`, `Day`, and `Hour`. The original `Date` and `Time` columns are then removed.
6. **Identify feature types:** Separate numerical and categorical columns. The processed dataset contains numerical columns only; no categorical columns were detected, so label encoding was not required for this run.
7. **Impute missing values:** Apply median imputation to numerical columns using `SimpleImputer`.
8. **Detect and treat outliers:** Use the Interquartile Range (IQR) rule to detect extreme values and clip values to the calculated lower and upper IQR limits.
9. **Scale features:** Apply `StandardScaler` to the numerical columns.
10. **Save the result:** Write the processed data to `Preprocessed_AirQualityUCI.csv`.

## Results from this run

| Check | Result |
|---|---:|
| Raw rows | 9,471 |
| Duplicate rows removed | 113 |
| Rows after duplicate removal | 9,358 |
| Completely empty columns removed | 2 |
| Missing values after imputation | 0 |
| Categorical columns detected | 0 |
| Outlier values detected by the script | 5,847 |
| Duplicate rows in final output | 0 |
| Final output shape | 9,358 rows × 17 columns |

The generated output file contains the 13 air-quality/environmental numeric attributes and the four derived time features (`Year`, `Month`, `Day`, and `Hour`). Its numerical features have been standardized by the script.

## Files

```text
01_Air_Quality_Data_Preprocessing/
├── README.md
├── AirQualityUCI.csv
├── air_quality_preprocessing.py
└── Preprocessed_AirQualityUCI.csv
```

The file list above assumes that `Code.py` is renamed to `air_quality_preprocessing.py`. If you keep its current name, use `Code.py` instead.

## Requirements

- Python 3
- pandas
- NumPy
- scikit-learn

Install the required libraries:

```bash
pip install pandas numpy scikit-learn
```

## How to run

Keep the raw dataset and Python script in the same directory, then run:

```bash
python air_quality_preprocessing.py
```

The script reads `AirQualityUCI.csv` and writes `Preprocessed_AirQualityUCI.csv` to the current working directory.

## Important implementation notes

- **Categorical encoding:** The code contains a `LabelEncoder` step, but this dataset produced no categorical columns after date/time processing. Therefore, no categorical values were actually encoded in this run.
- **Calendar features and IQR clipping:** The current script applies IQR clipping to every numerical column, including `Year`, `Month`, `Day`, and `Hour`. In the generated output, `Year` becomes constant because the less frequent year is clipped to the dominant year. Consider excluding calendar fields from IQR clipping before using this dataset for analysis or modelling.
- **High-missingness feature:** `NMHC(GT)` has a very large proportion of missing readings. Median imputation followed by IQR clipping makes this feature constant in the generated output. Review whether to retain this feature or use a different missing-data strategy.
- **Model-training use:** This script fits the imputer, IQR limits, and scaler on the complete dataset. For a predictive modelling workflow, split the data first and fit preprocessing steps on the training set only, then apply the fitted transformations to validation/test data to avoid data leakage.

## Conclusion

The experiment removes empty columns and duplicate records, replaces the dataset's `-200` missing-value marker, derives numerical time features, imputes missing numerical values, checks and clips outliers, and standardizes the resulting features. The processed CSV is saved as `Preprocessed_AirQualityUCI.csv` for further analysis. Review the implementation notes above—particularly the treatment of `Year` and `NMHC(GT)`—before using the output for downstream modelling.

