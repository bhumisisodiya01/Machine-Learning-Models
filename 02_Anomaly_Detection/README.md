# Air Quality Anomaly Detection

An implementation of unsupervised anomaly detection techniques on the preprocessed **AirQualityUCI** dataset. The experiment compares **Isolation Forest**, **Local Outlier Factor (LOF)**, and **One-Class SVM** using an IQR-based statistical reference and PCA visualizations.

## Objective

Identify unusual air-quality sensor observations that may indicate abnormal pollution conditions, unusual sensor behaviour, or possible sensor faults. Compare the three techniques by the number and percentage of anomalies detected, execution time, and agreement with an IQR-based reference.

## Dataset

The experiment uses the preprocessed AirQualityUCI dataset. It contains **9,358 hourly observations** collected by an air-quality monitoring system in Milan, Italy. Measurements include pollutant concentrations, gas-sensor responses, temperature, relative humidity, and absolute humidity.

The input file expected by the script is:

```text
Preprocessed_AirQualityUCI.csv
```

The preprocessing experiment that creates this file is maintained separately. Place the preprocessed CSV in the same directory as the anomaly-detection script before running it.

## Workflow

1. **Load the preprocessed data** – read the 9,358-row dataset and inspect its dimensions and columns.
2. **Select features** – exclude `NMHC(GT)`, `Year`, `Month`, `Day`, and `Hour`. The models use the following 12 air-quality and sensor features:

   - `CO(GT)`
   - `PT08.S1(CO)`
   - `C6H6(GT)`
   - `PT08.S2(NMHC)`
   - `NOx(GT)`
   - `PT08.S3(NOx)`
   - `NO2(GT)`
   - `PT08.S4(NO2)`
   - `PT08.S5(O3)`
   - `T`
   - `RH`
   - `AH`

3. **Check missing values** – inspect the selected features and use median imputation only if missing values remain. The supplied preprocessed input had no missing values.
4. **Create IQR reference labels** – calculate the first quartile (Q1), third quartile (Q3), and interquartile range for every selected feature:

   ```text
   IQR = Q3 - Q1
   Lower limit = Q1 - 1.5 * IQR
   Upper limit = Q3 + 1.5 * IQR
   ```

   A row is labelled as an anomaly if at least one selected feature falls outside its IQR limits. The reference labels are `0 = Normal` and `1 = Anomaly`.
5. **Run three unsupervised algorithms** – fit Isolation Forest, LOF, and One-Class SVM on the same 12 selected features.
6. **Compare results** – calculate detected anomaly counts, anomaly percentages, execution times, and agreement with the IQR reference labels.
7. **Visualize with PCA** – reduce the selected features to two principal components for 2D scatter plots. PCA is used for visualization only; it does not perform the anomaly detection.
8. **Save predictions** – write the data and reference/model labels to `AirQuality_Anomaly_Results.csv`.

## Algorithms and configuration

| Algorithm | Configuration | Main idea |
|---|---|---|
| Isolation Forest | `n_estimators=100`, `contamination=0.05`, `random_state=42` | Anomalies are easier to isolate using random decision trees. |
| Local Outlier Factor (LOF) | `n_neighbors=20`, `contamination=0.05` | Compares each observation's local density with that of its neighbours. |
| One-Class SVM | `kernel="rbf"`, `gamma="scale"`, `nu=0.05` | Learns a boundary around normal observations; points outside it are treated as anomalies. |

For all three scikit-learn models, the prediction convention is `1 = Normal` and `-1 = Anomaly`.

## Results

The following values are from the recorded experiment run on 9,358 observations and 12 selected features.

| Method | Normal observations | Anomalies detected | Anomaly percentage | IQR-reference agreement | Recorded execution time |
|---|---:|---:|---:|---:|---:|
| IQR reference | 8,284 | 1,074 | 11.48% | Reference | — |
| Isolation Forest | 8,890 | 468 | 5.00% | **90.49%** | 0.3990 s |
| LOF | 8,890 | 468 | 5.00% | 85.30% | 0.5234 s |
| One-Class SVM | 8,907 | 451 | 4.82% | 87.32% | 0.6676 s |

**Best agreement with the IQR reference in this run:** Isolation Forest (90.49%). The recorded execution times are environment-dependent and may differ on another machine.

### Important interpretation note

The AirQualityUCI dataset does not provide ground-truth anomaly labels. The IQR method is therefore used as a statistical reference, not as verified ground truth. The reported percentages are **agreement with IQR-generated labels**, not true real-world model accuracy. The IQR reference marks a row anomalous when any one of the 12 selected features is outside its individual IQR limits.

The LOF run also produced a scikit-learn warning that duplicate values may affect its results. Interpret the LOF comparison with this warning in mind.

## PCA visualization

PCA reduces the selected 12-dimensional data to two components for plotting:

- **PC1:** 56.04% of the variance explained.
- **PC2:** 20.62% of the variance explained.
- **Combined:** 76.66% of the variance represented in the 2D plots.

The script generates separate normal-versus-anomaly scatter plots for Isolation Forest, LOF, and One-Class SVM, plus an accuracy-comparison bar chart. In the scatter plots, blue represents normal observations and red represents anomalies.

## Output file

`AirQuality_Anomaly_Results.csv` contains **9,358 rows and 21 columns**: the 17 columns from the preprocessed dataset plus four label columns:

| Column | Meaning |
|---|---|
| `Reference_Anomaly` | IQR reference label (`0 = Normal`, `1 = Anomaly`) |
| `IsolationForest` | Isolation Forest output (`1 = Normal`, `-1 = Anomaly`) |
| `LOF` | LOF output (`1 = Normal`, `-1 = Anomaly`) |
| `OneClassSVM` | One-Class SVM output (`1 = Normal`, `-1 = Anomaly`) |

Note that the saved model columns retain scikit-learn's `1` / `-1` convention, while the reference column uses `0` / `1`.

## Requirements

- Python 3.9 or later
- pandas
- NumPy
- Matplotlib
- scikit-learn

Install the dependencies:

```bash
python -m pip install pandas numpy matplotlib scikit-learn
```

## How to run

Keep the script, input CSV, and this README in the same folder. For example:

```text
02_Air_Quality_Anomaly_Detection/
├── README.md
├── anomaly_detection.py
├── Preprocessed_AirQualityUCI.csv
└── AirQuality_Anomaly_Results.csv   # generated after running
```

Run the script from that folder:

```bash
python anomaly_detection.py
```

The program prints the dataset details, reference counts, model comparison, execution times, and PCA variance information. It displays the visualizations and saves `AirQuality_Anomaly_Results.csv` in the current working directory.

## Conclusion

The experiment applied three unsupervised anomaly-detection approaches to the same 12 selected AirQualityUCI features. Isolation Forest had the highest agreement with the IQR-based reference in the recorded run (90.49%), followed by One-Class SVM (87.32%) and LOF (85.30%). The results illustrate how isolation, local density, and learned-boundary methods can identify different unusual observations in sensor data. Since no ground-truth anomaly labels are supplied, the comparison should be interpreted as agreement with a statistical reference rather than proof of real-world detection accuracy.
