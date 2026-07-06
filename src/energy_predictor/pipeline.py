"""Faithful .py conversion of ``Predicting_the_Energy_.ipynb``.

This is the notebook's end-to-end analysis as a single runnable script, with the
throwaway exploration cells (bare ``df``, plots) removed so it is importable and
side-effect-light. It reproduces the full modelling story: cleaning, imputation,
outlier clipping, RFE feature selection, the LinearRegression baseline, and the
tuned Lasso model.

Run:
    python -m energy_predictor.pipeline
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import RFE
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .data import NUMERIC_COLS, load_clean_raw


def run() -> dict:
    # --- Load + clean (notebook cells 1-14) ---
    df = load_clean_raw()

    # Impute Sub_metering_3 (notebook cell 13).
    imputer = IterativeImputer()
    df["Sub_metering_3"] = imputer.fit_transform(df[["Sub_metering_3"]])

    # Feature set for outlier handling (notebook cell 17).
    feature_cols = [
        "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
    ]

    # Hour + target (notebook cells 18, 20).
    df["Hour"] = pd.to_datetime(df["Time"], format="%H:%M:%S").dt.hour
    df["Energy_Consumed"] = df["Global_active_power"] * df["Hour"]

    # IQR outlier clipping (notebook cell 22).
    Q1 = df[feature_cols].quantile(0.25)
    Q3 = df[feature_cols].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    for col in feature_cols:
        df[col] = df[col].clip(lower=lower[col], upper=upper[col])

    # --- RFE on full polynomial-expanded feature space (notebook cell 26) ---
    x = df.drop(columns=["Energy_Consumed", "Date", "Time"])
    y = df["Energy_Consumed"]
    X_std = StandardScaler().fit_transform(x)
    poly = PolynomialFeatures()
    X_poly = poly.fit_transform(X_std)
    feature_names = poly.get_feature_names_out(input_features=x.columns)
    X_poly_df = pd.DataFrame(X_poly, columns=feature_names, index=x.index)

    x_train, x_test, y_train, y_test = train_test_split(
        X_poly_df, y, test_size=0.2, random_state=42
    )
    estimator = LinearRegression()
    selector = RFE(estimator=estimator, n_features_to_select=5, step=1)
    selector.fit(x_train, y_train)
    print("Selected Features:", list(x_train.columns[selector.support_]))

    # --- Final compact model (notebook cells 27-30) ---
    df["Global_active_power Global_intensity"] = (
        df["Global_active_power"] * df["Global_intensity"]
    )
    df["Global_intensity^2"] = df["Global_intensity"] * df["Global_intensity"]
    x_ = df[[
        "Global_active_power", "Hour",
        "Global_active_power Global_intensity", "Global_intensity^2",
    ]]
    y = df["Energy_Consumed"]

    X_std = StandardScaler().fit_transform(x_)
    X_poly = PolynomialFeatures().fit_transform(X_std)
    x_train, x_test, y_train, y_test = train_test_split(
        X_poly, y, test_size=0.2, random_state=42
    )

    linreg = LinearRegression().fit(x_train, y_train)
    lin_pred = linreg.predict(x_test)
    print("LinearRegression  R2:", r2_score(y_test, lin_pred))

    # Tuned Lasso (notebook cell 31).
    grid = GridSearchCV(
        Lasso(), {"alpha": [0.01, 1, 10], "max_iter": [100, 200]}, cv=5, scoring="r2"
    )
    grid.fit(x_train, y_train)
    lasso_pred = grid.predict(x_test)
    metrics = {
        "mse": float(mean_squared_error(y_test, lasso_pred)),
        "mae": float(mean_absolute_error(y_test, lasso_pred)),
        "r2": float(r2_score(y_test, lasso_pred)),
        "best_params": grid.best_params_,
    }
    print("Tuned Lasso metrics:", metrics)

    # Cross-validation of the RFE-selected model (notebook cell 34).
    cv = cross_val_score(estimator, selector.transform(X_poly_df), df["Energy_Consumed"],
                         cv=5, scoring="r2")
    print("CV R2:", cv, cv.mean())
    return metrics


if __name__ == "__main__":
    run()
