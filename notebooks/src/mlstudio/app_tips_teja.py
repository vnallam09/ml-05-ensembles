"""app_tips_teja.py - my custom Phase 5 project.

A supervised regression problem: predict restaurant tip amount from the bill
and party details, comparing a single decision tree against two ensembles
(random forest, gradient boosting), the same comparison pattern taught in
notebooks/ml_05_ensembles.ipynb, applied to a new dataset and a new,
continuous target.

Author: Venkat Teja Nallamothu
Date: 2026-08

Process:
    - Load the tips dataset (saved from seaborn.load_dataset("tips")).
    - Encode categorical features and split into train/test.
    - Fit a single decision tree baseline and two ensembles.
    - Compare MAE, RMSE, and R-squared on held-out data.
    - Chart feature importances from the winning ensemble.
    - Try two n_estimators settings for the random forest to check for
      diminishing returns.
    - Predict one new case.

Data Source:
- data/raw/tips_teja.csv (244 restaurant bills, saved from Seaborn's
  built-in "tips" dataset: https://github.com/mwaskom/seaborn-data)

Terminal command to run this file from the root project folder:

uv run python -m mlstudio.app_tips_teja
"""

# === Section 1a. DECLARE IMPORTS ===

import logging
from typing import Final

from datafun_toolkit.logger import get_logger, log_header
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

# === Section 1b. CONFIGURE LOGGER ONCE PER MODULE ===

LOG: logging.Logger = get_logger("ML", level="DEBUG")
log_header(LOG, "ML")

# === Section 1c. Global Constants and Configuration ===

DATASET_NAME: Final[str] = "tips_teja"

# ANALYST CHOICE - the continuous target to predict.
TARGET_COL: Final[str] = "tip"

# Raw columns used as features before one-hot encoding.
NUMERIC_FEATURE_COLS: Final[list[str]] = ["total_bill", "size"]
CATEGORICAL_FEATURE_COLS: Final[list[str]] = ["sex", "smoker", "day", "time"]

TEST_SIZE: Final[float] = 0.20
RANDOM_STATE: Final[int] = 42

# === Section 1d. Pandas Configuration for Display ===

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 120)


# === Section 2. Load the Data ===


def load_data() -> pd.DataFrame:
    """Load the tips dataset from the data/raw folder."""
    LOG.info(f"Loading dataset: {DATASET_NAME}")

    df: pd.DataFrame = pd.read_csv(f"data/raw/{DATASET_NAME}.csv")

    LOG.info(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    LOG.debug(f"\n{df.head()}")

    return df


# === Section 3. Encode Features ===


def make_model_view(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode categorical features and build the modeling view.

    WHY: Tree models need numbers, not category labels. drop_first=True
    drops one category per column as the baseline, avoiding redundant columns.
    """
    LOG.info("Encoding categorical features")

    required: list[str] = [TARGET_COL, *NUMERIC_FEATURE_COLS, *CATEGORICAL_FEATURE_COLS]
    df_clean: pd.DataFrame = df.dropna(subset=required).copy()

    df_encoded: pd.DataFrame = pd.get_dummies(
        df_clean[[*NUMERIC_FEATURE_COLS, *CATEGORICAL_FEATURE_COLS, TARGET_COL]],
        columns=CATEGORICAL_FEATURE_COLS,
        drop_first=True,
    )

    feature_cols: list[str] = [c for c in df_encoded.columns if c != TARGET_COL]

    LOG.info(f"Model rows: {df_encoded.shape[0]}")
    LOG.info(f"Encoded feature columns: {feature_cols}")

    return df_encoded, feature_cols


# === Section 4. Split, Fit a Single Model and Two Ensembles ===


def fit_models(
    df_encoded: pd.DataFrame, feature_cols: list[str]
) -> tuple[
    DecisionTreeRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor,
    pd.DataFrame,
    pd.Series,
]:
    """Split into train/test, then fit a baseline tree and two ensembles."""
    LOG.info("Splitting into train and test")

    x = df_encoded[feature_cols]
    y = df_encoded[TARGET_COL]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    LOG.info(f"Train rows: {len(x_train)}")
    LOG.info(f"Test rows: {len(x_test)}")

    LOG.info("Fitting single tree + two ensembles")

    model_a = DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE)
    model_a.fit(x_train, y_train)
    LOG.debug("  fitted: single_tree")

    model_b = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)
    model_b.fit(x_train, y_train)
    LOG.debug("  fitted: random_forest")

    model_c = GradientBoostingRegressor(random_state=RANDOM_STATE)
    model_c.fit(x_train, y_train)
    LOG.debug("  fitted: gradient_boosting")

    return model_a, model_b, model_c, pd.DataFrame(x_test), pd.Series(y_test)


# === Section 5. Compare on Held-Out Data ===


def compare_models(
    model_a: DecisionTreeRegressor,
    model_b: RandomForestRegressor,
    model_c: GradientBoostingRegressor,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, float]]:
    """Score every model on the same test set, log and chart the results."""
    LOG.info("Comparing single tree vs. random forest vs. gradient boosting")

    results: dict[str, dict[str, float]] = {}
    for name, model in (
        ("single_tree", model_a),
        ("random_forest", model_b),
        ("gradient_boosting", model_c),
    ):
        y_pred = model.predict(x_test)
        mae: float = float(mean_absolute_error(y_test, y_pred))
        rmse: float = float(root_mean_squared_error(y_test, y_pred))
        r2: float = float(r2_score(y_test, y_pred))
        results[name] = {"mae": mae, "rmse": rmse, "r2": r2}
        LOG.info(f"  {name:18s} MAE={mae:.3f}  RMSE={rmse:.3f}  R-squared={r2:.3f}")

    best: str = max(results, key=lambda k: results[k]["r2"])
    LOG.info(f"Best model (by R-squared): {best}")

    fig, ax = plt.subplots(figsize=(9, 5))

    names = list(results.keys())
    r2_values = [results[n]["r2"] for n in names]

    bar_plt: Axes = sns.barplot(x=names, y=r2_values, ax=ax)
    bar_plt.set_title(
        "Single Model vs. Ensembles - Test R-squared (CLOSE chart to continue)"
    )
    bar_plt.set_xlabel("model")
    bar_plt.set_ylabel("test R-squared")

    return results


# === Section 6. Feature Importances (Winning Ensemble) ===


def make_importance_plot(
    model_b: RandomForestRegressor, feature_cols: list[str]
) -> None:
    """Chart the random forest's feature importances."""
    LOG.info("Creating chart: random forest feature importances")

    importances: np.ndarray = model_b.feature_importances_
    order: np.ndarray = np.argsort(importances)[::-1]

    LOG.info("Random forest feature importances (high to low):")
    for i in order:
        LOG.info(f"  {feature_cols[i]:20s} {importances[i]:.3f}")

    fig, ax = plt.subplots(figsize=(9, 5))

    x_values = [feature_cols[i] for i in order]
    y_values = importances[order]

    bar_plt: Axes = sns.barplot(x=x_values, y=y_values, ax=ax)
    bar_plt.set_title("Random Forest Feature Importances (CLOSE chart to continue)")
    bar_plt.set_xlabel("feature")
    bar_plt.set_ylabel("importance")
    bar_plt.tick_params(axis="x", rotation=30)


# === Section 7. Tune Hyperparameters (n_estimators) ===


def tune_n_estimators(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Compare a small and a large forest to check for diminishing returns."""
    LOG.info("Tuning random forest n_estimators")

    for n_estimators in (10, 500):
        model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=RANDOM_STATE
        )
        model.fit(x_train, y_train)
        r2: float = float(r2_score(y_test, model.predict(x_test)))
        LOG.info(f"  n_estimators={n_estimators:4d}  test R-squared={r2:.3f}")


# === Section 8. Predict One New Case ===


def predict_example(model_b: RandomForestRegressor, feature_cols: list[str]) -> None:
    """Use the fitted random forest to predict one new tip amount."""
    LOG.info("Predicting one new case")

    new_case = pd.DataFrame(
        [
            {
                "total_bill": 35.0,
                "size": 4,
                "sex_Male": 1,
                "smoker_Yes": 0,
                "day_Fri": 0,
                "day_Sat": 1,
                "day_Sun": 0,
                "time_Dinner": 1,
            }
        ]
    )
    new_case = new_case.reindex(columns=feature_cols, fill_value=0)

    predicted_tip: float = model_b.predict(new_case)[0]

    LOG.info(f"New case:\n{new_case}")
    LOG.info(f"Predicted tip: ${predicted_tip:.2f}")


# === Section 9. Summary and Next Steps ===


def summarize(
    df: pd.DataFrame, df_encoded: pd.DataFrame, results: dict[str, dict[str, float]]
) -> None:
    """Log a brief summary."""
    LOG.info("========================")
    LOG.info("SUMMARY")
    LOG.info("========================")
    LOG.info(f"Dataset: {DATASET_NAME}   Target: {TARGET_COL} (regression)")
    LOG.info(f"Original rows: {df.shape[0]}")
    LOG.info(f"Model rows: {df_encoded.shape[0]}")
    LOG.info("Compared: single tree vs. random forest vs. gradient boosting")
    for name, metrics in results.items():
        LOG.info(f"  {name:18s} R-squared={metrics['r2']:.3f}")


# === DEFINE THE MAIN FUNCTION THAT CALLS OTHER FUNCTIONS ===


def main() -> None:
    """Main function to run the custom ensembles workflow."""
    log_header(LOG, "ML")

    LOG.info("========================")
    LOG.info("START main()")
    LOG.info("========================")

    LOG.info("Load dataset..............")
    df = load_data()

    LOG.info("Encode features...........")
    df_encoded, feature_cols = make_model_view(df)

    LOG.info("Fit single tree + ensembles")
    model_a, model_b, model_c, x_test, y_test = fit_models(df_encoded, feature_cols)

    LOG.info("Compare on held-out data..")
    results = compare_models(model_a, model_b, model_c, x_test, y_test)

    LOG.info("Chart feature importances.")
    make_importance_plot(model_b, feature_cols)

    LOG.info("Tune n_estimators.........")
    x = df_encoded[feature_cols]
    y = df_encoded[TARGET_COL]
    x_train, _, y_train, _ = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    tune_n_estimators(pd.DataFrame(x_train), pd.Series(y_train), x_test, y_test)

    LOG.info("Predict one case..........")
    predict_example(model_b, feature_cols)

    LOG.info("Summarize workflow........")
    summarize(df, df_encoded, results)

    LOG.info(
        "----- in a script, call plt.show() once at the end to display all charts -----"
    )
    LOG.info(
        "----- in a script, CLOSE the chart windows with the close button to CONTINUE -----"
    )

    plt.show()

    LOG.info("Workflow complete")
    LOG.info("IMPORTANT: This script creates chart windows.")
    LOG.info("Close chart windows and terminate this process with CTRL+c as needed.")
    LOG.info("========================")
    LOG.info("Executed successfully!")
    LOG.info("========================")


# === CONDITIONAL EXECUTION GUARD ===

if __name__ == "__main__":
    main()
