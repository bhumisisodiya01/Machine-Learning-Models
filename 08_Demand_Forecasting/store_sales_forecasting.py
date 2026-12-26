"""End-to-end demand forecasting experiment for Kaggle Store Sales data.

This is an offline experiment pipeline. It does not create a Kaggle submission file.
It uses a chronological validation block, a later untouched test block, a seasonal-naive
baseline, and a LightGBM regressor trained on log1p(sales). Forecast-block predictions
are recursive so actual sales from within a holdout period are not used as later lags.
"""
from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

CAT_FEATURES = ["store_nbr", "family", "city", "state", "type", "cluster"]
NUM_FEATURES = [
    "onpromotion", "dcoilwtico", "is_holiday", "holiday_event_count",
    "is_work_day_event", "year", "month", "day", "dayofweek", "dayofyear",
    "weekofyear", "is_weekend", "is_payday", "lag_1", "lag_7", "lag_14",
    "lag_28", "rolling_mean_7", "rolling_mean_28", "rolling_std_7",
]
FEATURES = CAT_FEATURES + NUM_FEATURES
KEYS = ["store_nbr", "family"]
REQUIRED_FILES = [
    "train.csv", "test.csv", "stores.csv", "oil.csv",
    "holidays_events.csv", "transactions.csv", "sample_submission.csv",
]


def locate_or_extract_data(data_dir: str | Path, zip_path: Optional[str | Path] = None) -> Path:
    """Return a folder containing the Kaggle CSVs; safely extract if a ZIP is provided."""
    data_dir = Path(data_dir).expanduser().resolve()
    if zip_path:
        zip_path = Path(zip_path).expanduser().resolve()
        if not zip_path.exists():
            raise FileNotFoundError(f"ZIP file not found: {zip_path}")
        data_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            # The archive is expected to contain flat CSV files; avoid path traversal.
            for member in zf.infolist():
                name = Path(member.filename)
                if member.is_dir() or name.suffix.lower() != ".csv":
                    continue
                if name.name not in REQUIRED_FILES:
                    continue
                destination = data_dir / name.name
                with zf.open(member) as src, destination.open("wb") as dst:
                    dst.write(src.read())
    missing = [name for name in REQUIRED_FILES if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing CSV file(s) in {data_dir}: {', '.join(missing)}. "
            "Provide --zip-path or place the extracted CSVs in --data-dir."
        )
    return data_dir


def load_competition_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the six data tables needed by the experiment plus the official test table."""
    train = pd.read_csv(
        data_dir / "train.csv", parse_dates=["date"],
        dtype={"id": "int32", "store_nbr": "int16", "family": "category",
               "sales": "float32", "onpromotion": "int16"},
    )
    test = pd.read_csv(
        data_dir / "test.csv", parse_dates=["date"],
        dtype={"id": "int32", "store_nbr": "int16", "family": "category",
               "onpromotion": "int16"},
    )
    stores = pd.read_csv(
        data_dir / "stores.csv",
        dtype={"store_nbr": "int16", "city": "category", "state": "category",
               "type": "category", "cluster": "int16"},
    )
    oil = pd.read_csv(data_dir / "oil.csv", parse_dates=["date"], dtype={"dcoilwtico": "float32"})
    holidays = pd.read_csv(data_dir / "holidays_events.csv", parse_dates=["date"])
    transactions = pd.read_csv(
        data_dir / "transactions.csv", parse_dates=["date"],
        dtype={"store_nbr": "int16", "transactions": "float32"},
    )
    return train, test, stores, oil, holidays, transactions


def create_profile(train: pd.DataFrame, test: pd.DataFrame, stores: pd.DataFrame,
                   oil: pd.DataFrame, holidays: pd.DataFrame,
                   transactions: pd.DataFrame, output_dir: Path) -> Dict:
    """Summarize source tables and write an easy-to-explain data profile."""
    profile = {
        "train_rows": int(len(train)),
        "train_columns": list(train.columns),
        "train_date_min": str(train["date"].min().date()),
        "train_date_max": str(train["date"].max().date()),
        "unique_stores": int(train["store_nbr"].nunique()),
        "unique_product_families": int(train["family"].nunique()),
        "unique_dates": int(train["date"].nunique()),
        "zero_sales_rows": int((train["sales"] == 0).sum()),
        "zero_sales_percentage": float((train["sales"] == 0).mean() * 100),
        "sales_mean": float(train["sales"].mean()),
        "sales_median": float(train["sales"].median()),
        "sales_std": float(train["sales"].std()),
        "sales_min": float(train["sales"].min()),
        "sales_max": float(train["sales"].max()),
        "sales_q90": float(train["sales"].quantile(0.90)),
        "sales_q99": float(train["sales"].quantile(0.99)),
        "train_missing_values": {str(k): int(v) for k, v in train.isna().sum().items()},
        "duplicate_date_store_family_keys": int(train.duplicated(["date", "store_nbr", "family"]).sum()),
        "test_rows": int(len(test)),
        "test_date_min": str(test["date"].min().date()),
        "test_date_max": str(test["date"].max().date()),
        "stores_rows": int(len(stores)),
        "oil_rows": int(len(oil)),
        "oil_missing_values_before_imputation": int(oil["dcoilwtico"].isna().sum()),
        "holiday_event_rows": int(len(holidays)),
        "transaction_rows": int(len(transactions)),
        "transactions_note": "Loaded for source-data inventory but excluded as a same-day predictor because future transaction counts are not known for a multi-day forecast.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    lines = [
        "# Dataset information",
        "",
        "## Target and granularity",
        "Predict `sales` for each date × store × product-family row. Sales may be fractional and contain many zero values.",
        "",
        "## Main training-table profile",
        f"- Rows: {profile['train_rows']:,}",
        f"- Date range: {profile['train_date_min']} to {profile['train_date_max']}",
        f"- Dates: {profile['unique_dates']:,}; stores: {profile['unique_stores']}; product families: {profile['unique_product_families']}",
        f"- Sales mean / median: {profile['sales_mean']:.2f} / {profile['sales_median']:.2f}",
        f"- Sales range: {profile['sales_min']:.2f} to {profile['sales_max']:.2f}",
        f"- Zero-sales rows: {profile['zero_sales_rows']:,} ({profile['zero_sales_percentage']:.2f}%)",
        f"- Duplicate date-store-family keys: {profile['duplicate_date_store_family_keys']}",
        "",
        "## Input files",
        "- `train.csv`: historical sales target, date, store, family, promotion count.",
        "- `test.csv`: competition future dates and known promotion counts (not used to create this experiment's internal test result).",
        "- `stores.csv`: city, state, store type, and cluster metadata.",
        "- `oil.csv`: daily Ecuador oil prices; missing price values are interpolated in date order and edge-filled.",
        "- `holidays_events.csv`: national, regional, and local events mapped to matching stores; transferred dates are excluded from the active event flag.",
        "- `transactions.csv`: store transaction counts; inventoried but not used as a same-day input to avoid target-date availability leakage.",
        "- `sample_submission.csv`: format reference only; this experiment intentionally creates no Kaggle submission file.",
        "",
        "## Missing values in training input",
    ]
    lines.extend([f"- `{col}`: {count:,}" for col, count in profile["train_missing_values"].items()])
    (output_dir / "data_profile.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return profile


def prepare_auxiliary_features(stores: pd.DataFrame, oil: pd.DataFrame,
                               holidays: pd.DataFrame, train_dates: pd.Series,
                               test_dates: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, list]]:
    """Create date-level oil features and geographically relevant holiday features."""
    date_min = min(pd.to_datetime(train_dates).min(), pd.to_datetime(test_dates).min())
    date_max = max(pd.to_datetime(train_dates).max(), pd.to_datetime(test_dates).max())
    all_dates = pd.date_range(date_min, date_max, freq="D")
    oil_daily = oil.drop_duplicates("date").set_index("date").reindex(all_dates)
    oil_daily.index.name = "date"
    oil_daily["dcoilwtico"] = oil_daily["dcoilwtico"].interpolate(method="linear").ffill().bfill()
    oil_daily = oil_daily.reset_index()
    oil_daily["dcoilwtico"] = oil_daily["dcoilwtico"].astype("float32")

    stores_plain = stores.copy()
    for col in ["city", "state", "type"]:
        stores_plain[col] = stores_plain[col].astype(str)
    store_numbers = stores_plain["store_nbr"].tolist()
    records = []
    events = holidays.copy()
    events["transferred"] = events["transferred"].astype(str).str.lower().eq("true")
    for ev in events.itertuples(index=False):
        if bool(ev.transferred):
            continue
        if ev.locale == "National":
            matched = store_numbers
        elif ev.locale == "Regional":
            matched = stores_plain.loc[stores_plain["state"] == str(ev.locale_name), "store_nbr"].tolist()
        elif ev.locale == "Local":
            matched = stores_plain.loc[stores_plain["city"] == str(ev.locale_name), "store_nbr"].tolist()
        else:
            matched = []
        if not matched:
            continue
        is_work_day = int(str(ev.type) == "Work Day")
        is_holiday = int(not is_work_day)
        for store_num in matched:
            records.append({
                "date": pd.Timestamp(ev.date), "store_nbr": int(store_num),
                "is_holiday": is_holiday, "holiday_event_count": is_holiday,
                "is_work_day_event": is_work_day,
            })
    if records:
        holiday_store = pd.DataFrame.from_records(records).groupby(
            ["date", "store_nbr"], as_index=False
        ).agg({
            "is_holiday": "max", "holiday_event_count": "sum", "is_work_day_event": "max"
        })
    else:
        holiday_store = pd.DataFrame(columns=["date", "store_nbr", "is_holiday", "holiday_event_count", "is_work_day_event"])
    for col in ["is_holiday", "holiday_event_count", "is_work_day_event"]:
        holiday_store[col] = holiday_store[col].astype("float32")

    categories = {
        "store_nbr": sorted(int(v) for v in stores["store_nbr"].unique()),
        "family": [],  # Set by the caller from the training table categories.
    }
    categories["city"] = sorted(str(v) for v in stores_plain["city"].unique())
    categories["state"] = sorted(str(v) for v in stores_plain["state"].unique())
    categories["type"] = sorted(str(v) for v in stores_plain["type"].unique())
    categories["cluster"] = sorted(int(v) for v in stores["cluster"].unique())
    return oil_daily, holiday_store, categories


def add_missing_closed_days(train: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
    """Insert fully absent calendar dates as zero-sales days for every store-family series.

    In this dataset, four December 25 dates are absent for every store/family. Treating
    those source-wide gaps as closed/zero-sales days preserves true calendar lags rather
    than allowing lag_1 to jump from December 24 to December 26.
    """
    date_index = pd.DatetimeIndex(train["date"].drop_duplicates().sort_values())
    full_index = pd.date_range(date_index.min(), date_index.max(), freq="D")
    missing_dates = full_index.difference(date_index)
    if len(missing_dates) == 0:
        return train, []
    combos = train[KEYS].drop_duplicates().copy()
    combos["_key"] = 1
    missing = pd.DataFrame({"date": missing_dates, "_key": 1})
    synthetic = missing.merge(combos, on="_key", how="inner").drop(columns="_key")
    synthetic["onpromotion"] = np.int16(0)
    synthetic["sales"] = np.float32(0.0)
    synthetic["family"] = pd.Categorical(synthetic["family"], categories=train["family"].cat.categories)
    required = train[["date", "store_nbr", "family", "onpromotion", "sales"]]
    completed = pd.concat([required, synthetic[required.columns]], ignore_index=True)
    completed["family"] = pd.Categorical(completed["family"], categories=train["family"].cat.categories)
    completed.sort_values(["date", "store_nbr", "family"], inplace=True)
    completed.reset_index(drop=True, inplace=True)
    return completed, [str(d.date()) for d in missing_dates]


def add_static_features(raw: pd.DataFrame, stores: pd.DataFrame, oil_daily: pd.DataFrame,
                        holiday_store: pd.DataFrame, category_values: Dict[str, list]) -> pd.DataFrame:
    """Merge non-target features and derive calendar fields."""
    out = raw.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.merge(stores, on="store_nbr", how="left", validate="many_to_one")
    out = out.merge(oil_daily, on="date", how="left", validate="many_to_one")
    out = out.merge(holiday_store, on=["date", "store_nbr"], how="left", validate="many_to_one")
    out["dcoilwtico"] = out["dcoilwtico"].ffill().bfill().astype("float32")
    out[["is_holiday", "holiday_event_count", "is_work_day_event"]] = out[
        ["is_holiday", "holiday_event_count", "is_work_day_event"]
    ].fillna(0).astype("float32")
    dt = out["date"].dt
    out["year"] = dt.year.astype("int16")
    out["month"] = dt.month.astype("int8")
    out["day"] = dt.day.astype("int8")
    out["dayofweek"] = dt.dayofweek.astype("int8")
    out["dayofyear"] = dt.dayofyear.astype("int16")
    out["weekofyear"] = dt.isocalendar().week.astype("int16")
    out["is_weekend"] = dt.dayofweek.isin([5, 6]).astype("int8")
    month_end = (out["date"] + pd.offsets.MonthEnd(0)).dt.day
    out["is_payday"] = ((dt.day == 15) | (dt.day == month_end)).astype("int8")
    for col in CAT_FEATURES:
        out[col] = pd.Categorical(out[col], categories=category_values[col])
    return out


def add_lag_features(features: pd.DataFrame) -> pd.DataFrame:
    """Build target lags and rolling statistics using only earlier observations."""
    features = features.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    g = features.groupby(KEYS, sort=False, observed=True)["sales"]
    for lag in [1, 7, 14, 28]:
        features[f"lag_{lag}"] = g.shift(lag).astype("float32")
    features["rolling_mean_7"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean()).astype("float32")
    features["rolling_mean_28"] = g.transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean()).astype("float32")
    features["rolling_std_7"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=2).std()).astype("float32")
    return features


def make_history_matrix(sales_rows: pd.DataFrame) -> pd.DataFrame:
    """Make a compact date × (store,family) matrix for leakage-safe recursive forecasts."""
    matrix = sales_rows.pivot(index="date", columns=KEYS, values="sales").sort_index()
    full_dates = pd.date_range(matrix.index.min(), matrix.index.max(), freq="D")
    matrix = matrix.reindex(full_dates)
    matrix.index.name = "date"
    # The Kaggle table is complete; fail loudly if the data differs from that assumption.
    if matrix.isna().any().any():
        missing = int(matrix.isna().sum().sum())
        raise ValueError(f"Sales matrix has {missing:,} missing date/store/family cells; inspect source data before forecasting.")
    return matrix.astype("float32")


def fit_lightgbm(features: pd.DataFrame, train_end: pd.Timestamp,
                 n_estimators: int = 60, threads: int = -1) -> LGBMRegressor:
    """Fit LightGBM on log1p sales; the target transform aligns with RMSLE."""
    rows = features.loc[features["date"] <= train_end]
    if rows.empty:
        raise ValueError(f"No training rows on or before {train_end.date()}.")
    X = rows[FEATURES]
    y = np.log1p(np.clip(rows["sales"].to_numpy(dtype=np.float32), 0, None))
    model = LGBMRegressor(
        objective="regression", n_estimators=n_estimators, learning_rate=0.05,
        num_leaves=31, max_depth=-1, min_child_samples=80,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
        reg_lambda=1.0, random_state=42, n_jobs=threads, verbosity=-1,
    )
    model.fit(X, y, categorical_feature=CAT_FEATURES)
    return model


def recursive_forecast(model, future_rows: pd.DataFrame, history_start: pd.DataFrame,
                       stores: pd.DataFrame, oil_daily: pd.DataFrame,
                       holiday_store: pd.DataFrame, category_values: Dict[str, list],
                       baseline: bool = False, log_offset: float = 0.0) -> pd.DataFrame:
    """Forecast a contiguous block, feeding predictions (not actuals) into future lags."""
    history = history_start.copy()
    future_dates = sorted(pd.to_datetime(future_rows["date"].unique()))
    combo_frame = history.columns.to_frame(index=False)
    combo_frame.columns = KEYS
    predictions = []
    one_day = pd.Timedelta(days=1)
    for day in future_dates:
        # Reindex to the exact historical matrix column order to keep predictions aligned.
        rows_for_day = future_rows.loc[future_rows["date"] == day, ["date", "store_nbr", "family", "onpromotion"]]
        rows_for_day = rows_for_day.set_index(KEYS).reindex(history.columns).reset_index()
        rows_for_day["date"] = pd.Timestamp(day)
        if baseline:
            pred = history.loc[pd.Timestamp(day) - pd.Timedelta(days=7)].to_numpy(dtype=np.float32)
        else:
            x = add_static_features(rows_for_day, stores, oil_daily, holiday_store, category_values)
            for lag in [1, 7, 14, 28]:
                x[f"lag_{lag}"] = history.loc[pd.Timestamp(day) - pd.Timedelta(days=lag)].to_numpy(dtype=np.float32)
            last7 = history.loc[pd.Timestamp(day) - pd.Timedelta(days=7):pd.Timestamp(day) - one_day]
            last28 = history.loc[pd.Timestamp(day) - pd.Timedelta(days=28):pd.Timestamp(day) - one_day]
            x["rolling_mean_7"] = last7.mean(axis=0).to_numpy(dtype=np.float32)
            x["rolling_mean_28"] = last28.mean(axis=0).to_numpy(dtype=np.float32)
            x["rolling_std_7"] = last7.std(axis=0, ddof=1).fillna(0).to_numpy(dtype=np.float32)
            pred_log = model.predict(x[FEATURES]) + float(log_offset)
            pred = np.expm1(pred_log).astype(np.float32)
            pred = np.clip(pred, 0, None)
        actual_day = future_rows.loc[future_rows["date"] == day, ["store_nbr", "family", "sales"]].set_index(KEYS)
        actual = actual_day.reindex(history.columns)["sales"].to_numpy(dtype=np.float32)
        day_result = combo_frame.copy()
        day_result["date"] = pd.Timestamp(day)
        day_result["actual_sales"] = actual
        day_result["predicted_sales"] = pred
        predictions.append(day_result)
        new_row = pd.DataFrame([pred], index=[pd.Timestamp(day)], columns=history.columns, dtype="float32")
        history = pd.concat([history, new_row], axis=0)
    return pd.concat(predictions, ignore_index=True)


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.clip(np.asarray(y_true, dtype=float), 0, None)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def calculate_metrics(prediction_df: pd.DataFrame, split_name: str, model_name: str) -> Dict:
    y = prediction_df["actual_sales"].to_numpy(dtype=float)
    p = np.clip(prediction_df["predicted_sales"].to_numpy(dtype=float), 0, None)
    return {
        "split": split_name,
        "model": model_name,
        "rows": int(len(prediction_df)),
        "RMSLE": rmsle(y, p),
        "MAE": float(np.mean(np.abs(y - p))),
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "WAPE_percent": float(np.sum(np.abs(y - p)) / max(np.sum(np.abs(y)), 1e-9) * 100),
    }


def save_plots(test_preds: pd.DataFrame, model: LGBMRegressor, output_dir: Path) -> None:
    daily = test_preds.groupby("date", as_index=False).agg(
        actual_sales=("actual_sales", "sum"), predicted_sales=("predicted_sales", "sum")
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(daily["date"], daily["actual_sales"], marker="o", label="Actual")
    ax.plot(daily["date"], daily["predicted_sales"], marker="o", label="LightGBM forecast")
    ax.set_title("Daily total sales: actual vs recursive forecast (held-out test block)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "test_daily_actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    plot_rows = test_preds.sample(n=min(6000, len(test_preds)), random_state=42)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(plot_rows["actual_sales"], plot_rows["predicted_sales"], s=8, alpha=0.25)
    lim = max(float(plot_rows["actual_sales"].quantile(0.99)), float(plot_rows["predicted_sales"].quantile(0.99)), 1.0)
    ax.plot([0, lim], [0, lim], linestyle="--", linewidth=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_title("Actual vs predicted sales (sample, axis capped at 99th percentile)")
    ax.set_xlabel("Actual sales")
    ax.set_ylabel("Predicted sales")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "test_actual_vs_predicted_scatter.png", dpi=160)
    plt.close(fig)

    importance = pd.DataFrame({"feature": FEATURES, "importance": model.feature_importances_}).sort_values("importance", ascending=False)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 7))
    top = importance.head(15).sort_values("importance")
    ax.barh(top["feature"], top["importance"])
    ax.set_title("Top 15 LightGBM feature importances")
    ax.set_xlabel("Split importance")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=160)
    plt.close(fig)

    family_rows = []
    for family, group in test_preds.groupby("family", observed=True):
        actual = group["actual_sales"].to_numpy(dtype=float)
        predicted = group["predicted_sales"].to_numpy(dtype=float)
        family_rows.append({
            "family": str(family),
            "RMSLE": rmsle(actual, predicted),
            "MAE": float(np.mean(np.abs(actual - predicted))),
            "rows": int(len(group)),
        })
    fam = pd.DataFrame(family_rows).sort_values("RMSLE")
    fam.to_csv(output_dir / "test_metrics_by_family.csv", index=False)


def write_experiment_report(profile: Dict, metrics: pd.DataFrame,
                            train_end: pd.Timestamp, validation_start: pd.Timestamp,
                            validation_end: pd.Timestamp, test_start: pd.Timestamp,
                            test_end: pd.Timestamp, n_estimators: int, output_dir: Path, log_bias: float) -> None:
    metric_lines = ["| Split | Model | Rows | RMSLE (lower is better) | MAE | RMSE | WAPE (%) |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in metrics.itertuples(index=False):
        metric_lines.append(f"| {row.split} | {row.model} | {row.rows:,} | {row.RMSLE:.5f} | {row.MAE:.3f} | {row.RMSE:.3f} | {row.WAPE_percent:.2f} |")
    report = f"""# Demand Forecasting Experiment: Store Sales Time Series

## Objective

Forecast daily grocery sales for each store and product family using historical demand and known contextual variables. This is an offline experiment; no Kaggle submission file is generated.

## Dataset information

The data is from Kaggle's [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/) competition. The official task predicts sales for product families at individual stores. The training table has **{profile['train_rows']:,} rows**, covering **{profile['train_date_min']} to {profile['train_date_max']}**, with **{profile['unique_stores']} stores** and **{profile['unique_product_families']} product families**. The median sales value is {profile['sales_median']:.2f}; {profile['zero_sales_percentage']:.2f}% of rows have zero sales, so the target is zero-heavy and strongly right-skewed.

## Preprocessing and feature engineering

1. Parsed dates and used compact numeric/categorical data types where possible.
2. Joined store metadata (`city`, `state`, `type`, `cluster`) by store number.
3. Interpolated missing daily oil prices in date order and filled any boundary gaps.
4. Mapped active national holidays/events to all stores, regional events to stores in the matching state, and local events to stores in the matching city. Transferred entries are excluded from the active holiday flag; Work Day events are represented separately.
5. Extracted calendar features: year, month, day, day of week, day of year, ISO week, weekend flag, and a payday/month-end flag.
6. The four dates absent from all source series (December 25 in 2013–2016) were inserted as zero-sales closure days to preserve the daily calendar for lag calculation. Generated target-history features for each store-family series: sales lags at 1, 7, 14, and 28 days; trailing 7- and 28-day means; and trailing 7-day standard deviation. Every rolling feature is shifted by one day, so the current target is not included.
7. Kept categoricals as categorical inputs for LightGBM rather than one-hot encoding 3 million rows. No standardization is needed for tree-based models. Sales were transformed with `log1p` for model fitting, then converted back with `expm1` and clipped to non-negative values.

`transactions.csv` was inspected but not used as a same-day predictor because transaction counts for future forecast dates are not provided. This avoids relying on information unavailable at the time of a multi-day forecast.

## Train / validation / test protocol

The split is chronological, not random:

- **Training:** through {train_end.date()}
- **Validation:** {validation_start.date()} through {validation_end.date()} ({(validation_end-validation_start).days+1} days)
- **Final test:** {test_start.date()} through {test_end.date()} ({(test_end-test_start).days+1} days)

The model is first trained through the training cutoff and compared with a 7-day seasonal-naive baseline on the validation block. A single log-space bias offset is estimated from the validation residuals to correct systematic under-forecasting; this offset is frozen and applied during final test forecasting. The model is then refit through the validation end date and evaluated on the later test block. Predictions within both blocks are recursive: after predicting one day, the predicted values—not the actual values—are used to build later lags in the same block. This is closer to a multi-day forecast and avoids within-block target leakage.

## Models

- **Baseline:** weekly seasonal naive forecast, using sales from the same store-family series seven days earlier. When the reference day is inside the forecast block, it uses the prior prediction.
- **Main model: LightGBM gradient-boosted decision trees.** LightGBM efficiently handles this large structured dataset, categorical store/product context, non-linear interactions, promotions, lagged sales, and calendar effects. Hyperparameters: `n_estimators={n_estimators}`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=80`, `subsample=0.85`, `colsample_bytree=0.85`, L2 regularization 1.0, and random seed 42. Validation-derived log-bias offset used for the final test block: `{log_bias:.5f}`.

## Evaluation metrics

RMSLE is the primary metric because it evaluates errors on `log(1 + sales)`, giving relative errors more influence than raw large-volume errors. MAE and RMSE are included for absolute-error context. WAPE is total absolute error divided by total actual sales. Lower is better for all four metrics.

{chr(10).join(metric_lines)}

## Results interpretation

Compare LightGBM against the seasonal-naive baseline separately on validation and test. A lower validation RMSLE supports the model choice; test RMSLE estimates performance on a later unseen period. Feature importance is saved in `feature_importance.csv` and `feature_importance.png` and should be interpreted as model reliance, not proof of causal effect. Daily aggregate comparisons and a sampled actual-vs-predicted plot are also saved.

## Output files

- `data_profile.json` / `data_profile.md`: source data description and checks.
- `metrics.csv`: baseline and LightGBM metrics for validation and test.
- `validation_predictions.csv` / `test_evaluation_predictions.csv`: internal held-out predictions with actual values for evaluation; not Kaggle submission files.
- `lightgbm_model.joblib`: final model fitted through the validation end date.
- `feature_importance.csv` / `.png`, daily forecast chart, scatter chart, and family-level test metrics.

## Limitations

This is a strong tabular ML experiment, not a guarantee of leaderboard-level accuracy. The validation and test periods are short recent blocks from the same retailer, which is suitable for a course experiment but may not represent longer seasonal shifts. Holiday mapping is rule-based, and same-day transactions are intentionally excluded to prevent target-date availability leakage. Model tuning is kept limited so the holdout test remains a genuine evaluation period.

## Reference

Kaggle, *Store Sales – Time Series Forecasting*, dataset description and file documentation: https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data
"""
    (output_dir / "experiment_report.md").write_text(report, encoding="utf-8")


def run_pipeline(data_dir: str | Path = "data", zip_path: Optional[str | Path] = None,
                 output_dir: str | Path = "outputs", n_estimators: int = 60,
                 threads: int = -1) -> pd.DataFrame:
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = locate_or_extract_data(data_dir, zip_path)
    print(f"[1/7] Reading competition data from {data_dir}", flush=True)
    train, kaggle_test, stores, oil, holidays, transactions = load_competition_data(data_dir)
    train.sort_values(["date", "store_nbr", "family"], inplace=True)
    train.reset_index(drop=True, inplace=True)
    kaggle_test.sort_values(["date", "store_nbr", "family"], inplace=True)
    profile = create_profile(train, kaggle_test, stores, oil, holidays, transactions, output_dir)
    print(f"      train={len(train):,} rows; {profile['unique_stores']} stores; {profile['unique_product_families']} families; {profile['train_date_min']} to {profile['train_date_max']}", flush=True)

    print("[2/7] Preparing oil, holiday, store, and calendar features", flush=True)
    oil_daily, holiday_store, category_values = prepare_auxiliary_features(
        stores, oil, holidays, train["date"], kaggle_test["date"]
    )
    category_values["family"] = sorted(str(v) for v in train["family"].cat.categories)
    # Use a stable category definition for every train and forecast frame. Fill the four
    # source-wide Christmas closures so all lags represent calendar days, not previous rows.
    modeling_train, imputed_closed_dates = add_missing_closed_days(train)
    profile["calendar_dates_imputed_as_zero_sales"] = imputed_closed_dates
    (output_dir / "data_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    with (output_dir / "data_profile.md").open("a", encoding="utf-8") as f:
        f.write("\n- Fully absent calendar dates inserted as zero-sales closure days for modeling lags: " + (", ".join(imputed_closed_dates) if imputed_closed_dates else "none") + "\n")
    raw_train = modeling_train[["date", "store_nbr", "family", "onpromotion", "sales"]].copy()
    featured = add_static_features(raw_train, stores, oil_daily, holiday_store, category_values)
    del raw_train
    print(f"[3/7] Creating lag and rolling-window features (inserted closed dates: {', '.join(imputed_closed_dates) if imputed_closed_dates else 'none'})", flush=True)
    featured = add_lag_features(featured)

    max_date = pd.Timestamp(train["date"].max())
    test_end = max_date
    test_start = test_end - pd.Timedelta(days=14)
    validation_end = test_start - pd.Timedelta(days=1)
    validation_start = validation_end - pd.Timedelta(days=15)
    train_end = validation_start - pd.Timedelta(days=1)
    if featured.loc[featured["date"] <= train_end].empty:
        raise ValueError("The dataset is too short for the configured train/validation/test split.")
    print("[4/7] Time-based split", flush=True)
    print(f"      train through {train_end.date()} | validation {validation_start.date()} to {validation_end.date()} | test {test_start.date()} to {test_end.date()}", flush=True)

    history_all = make_history_matrix(modeling_train[["date", "store_nbr", "family", "sales"]])
    val_history = history_all.loc[history_all.index <= train_end].copy()
    val_rows = modeling_train.loc[(modeling_train["date"] >= validation_start) & (modeling_train["date"] <= validation_end), ["date", "store_nbr", "family", "onpromotion", "sales"]].copy()
    test_rows = modeling_train.loc[(modeling_train["date"] >= test_start) & (modeling_train["date"] <= test_end), ["date", "store_nbr", "family", "onpromotion", "sales"]].copy()

    print(f"[5/7] Fit initial LightGBM model ({n_estimators} boosting rounds) and forecast validation recursively", flush=True)
    validation_model = fit_lightgbm(featured, train_end, n_estimators=n_estimators, threads=threads)
    val_model_preds = recursive_forecast(validation_model, val_rows, val_history, stores, oil_daily, holiday_store, category_values, baseline=False)
    val_base_preds = recursive_forecast(None, val_rows, val_history, stores, oil_daily, holiday_store, category_values, baseline=True)
    validation_log_bias = float(np.mean(np.log1p(np.clip(val_model_preds["actual_sales"].to_numpy(), 0, None)) - np.log1p(np.clip(val_model_preds["predicted_sales"].to_numpy(), 0, None))))
    print(f"      validation log-bias calibration offset: {validation_log_bias:.5f}", flush=True)

    print("[6/7] Refit through validation period and evaluate on the later held-out test block", flush=True)
    final_model = fit_lightgbm(featured, validation_end, n_estimators=n_estimators, threads=threads)
    test_history = history_all.loc[history_all.index <= validation_end].copy()
    test_model_preds = recursive_forecast(final_model, test_rows, test_history, stores, oil_daily, holiday_store, category_values, baseline=False, log_offset=validation_log_bias)
    test_base_preds = recursive_forecast(None, test_rows, test_history, stores, oil_daily, holiday_store, category_values, baseline=True)

    metrics_list = [
        calculate_metrics(val_base_preds, "validation", "Seasonal naive (lag 7)"),
        calculate_metrics(val_model_preds, "validation", "LightGBM"),
        calculate_metrics(test_base_preds, "test", "Seasonal naive (lag 7)"),
        calculate_metrics(test_model_preds, "test", "LightGBM + validation log-bias calibration"),
    ]
    metrics = pd.DataFrame(metrics_list)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    val_model_preds.to_csv(output_dir / "validation_predictions.csv", index=False)
    test_model_preds.to_csv(output_dir / "test_evaluation_predictions.csv", index=False)
    joblib.dump(final_model, output_dir / "lightgbm_model.joblib")
    save_plots(test_model_preds, final_model, output_dir)
    write_experiment_report(profile, metrics, train_end, validation_start, validation_end, test_start, test_end, n_estimators, output_dir, validation_log_bias)
    print("[7/7] Finished. Key metrics:", flush=True)
    print(metrics.to_string(index=False, formatters={"RMSLE": "{:.5f}".format, "MAE": "{:.3f}".format, "RMSE": "{:.3f}".format, "WAPE_percent": "{:.2f}".format}), flush=True)
    print(f"Artifacts saved to: {output_dir}", flush=True)
    print("No Kaggle submission file was created.", flush=True)
    return metrics


def find_dataset_zip(project_dir: Path, data_dir: Path) -> Optional[Path]:
    """Find the competition ZIP automatically when the CSVs are not already extracted."""
    if all((data_dir / name).is_file() for name in REQUIRED_FILES):
        return None

    zip_candidates = list(project_dir.glob("*.zip"))
    scored_candidates = []
    for candidate in zip_candidates:
        try:
            with zipfile.ZipFile(candidate, "r") as archive:
                # Compare basenames so archives with a containing folder also work.
                available_names = {
                    Path(member.filename.replace("\\", "/")).name.lower()
                    for member in archive.infolist()
                    if not member.is_dir()
                }
            matched = sum(name.lower() in available_names for name in REQUIRED_FILES)
            if matched:
                scored_candidates.append((matched, candidate.stat().st_size, candidate))
        except (zipfile.BadZipFile, OSError):
            continue

    if not scored_candidates:
        raise FileNotFoundError(
            "Could not find the Store Sales dataset ZIP.\n"
            f"Place the Kaggle dataset ZIP in this folder:\n  {project_dir}\n"
            f"or place all required CSV files inside:\n  {data_dir}\n"
            "The ZIP can have any filename; the script identifies it from its contents."
        )

    # Prefer the archive containing the most required CSV files; size breaks ties.
    scored_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    matched, _, chosen = scored_candidates[0]
    if matched < len(REQUIRED_FILES):
        raise FileNotFoundError(
            f"The best ZIP candidate is '{chosen.name}', but it contains only "
            f"{matched}/{len(REQUIRED_FILES)} required CSV files. Please use the full "
            "Store Sales - Time Series Forecasting dataset ZIP."
        )
    return chosen


def main() -> None:
    """Run the experiment using paths relative to this Python file, with no CLI needed."""
    project_dir = Path(__file__).resolve().parent
    data_dir = project_dir / "data"
    output_dir = project_dir / "outputs"

    print("=" * 72, flush=True)
    print("STORE SALES DEMAND FORECASTING EXPERIMENT", flush=True)
    print("Offline experiment only — no Kaggle submission will be created.", flush=True)
    print(f"Project folder: {project_dir}", flush=True)
    print("=" * 72, flush=True)

    try:
        zip_path = find_dataset_zip(project_dir, data_dir)
        if zip_path is not None:
            print(f"Dataset ZIP found automatically: {zip_path.name}", flush=True)
        else:
            print(f"Using CSV files already present in: {data_dir}", flush=True)

        run_pipeline(
            data_dir=data_dir,
            zip_path=zip_path,
            output_dir=output_dir,
            n_estimators=60,
            threads=4,
        )
        print("\nExperiment completed successfully.", flush=True)
        print(f"Open the results in: {output_dir}", flush=True)
    except FileNotFoundError as exc:
        print("\nDATASET FILE NOT FOUND", flush=True)
        print(str(exc), flush=True)
        print("\nCheck that the dataset ZIP is in the same folder as this .py file.", flush=True)
    except Exception as exc:
        print(f"\nThe experiment stopped because of: {type(exc).__name__}: {exc}", flush=True)
        print("Scroll up in the terminal for the traceback to locate the failing line.", flush=True)
        raise


if __name__ == "__main__":
    main()
