
"""
Data preprocessing for the irrigation Neural Network.
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)


FEATURE_COLUMNS = [
    "Crop_Type",
    "Temperature_C",
    "Humidity",
    "Rainfall_mm"
]

TARGET_COLUMN = "Irrigation_Depth_mm"

NUMERIC_FEATURES = [
    "Temperature_C",
    "Humidity",
    "Rainfall_mm"
]

CATEGORICAL_FEATURES = [
    "Crop_Type"
]


def load_dataset(path):

    df = pd.read_csv(path)

    required_columns = (
        FEATURE_COLUMNS
        + [TARGET_COLUMN, "Date"]
    )

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Dataset is missing columns: {missing}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=required_columns
    ).copy()

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna(
        subset=FEATURE_COLUMNS + [TARGET_COLUMN]
    )

    if (df[TARGET_COLUMN] < 0).any():
        raise ValueError(
            "Irrigation depth cannot be negative."
        )

    return df


def split_by_date(df):

    """
    Split chronologically so records from the same
    weather date cannot appear in different sets.
    """

    dates = np.sort(
        df["Date"].unique()
    )

    if len(dates) < 10:
        raise ValueError(
            "Not enough unique dates for splitting."
        )

    train_end = int(len(dates) * 0.70)
    validation_end = int(len(dates) * 0.85)

    train_dates = dates[:train_end]
    validation_dates = dates[
        train_end:validation_end
    ]
    test_dates = dates[validation_end:]

    train_df = df[
        df["Date"].isin(train_dates)
    ].copy()

    validation_df = df[
        df["Date"].isin(validation_dates)
    ].copy()

    test_df = df[
        df["Date"].isin(test_dates)
    ].copy()

    return train_df, validation_df, test_df


def create_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            )
        ]
    )


def prepare_features(
    train_df,
    validation_df,
    test_df
):

    preprocessor = create_preprocessor()

    X_train = preprocessor.fit_transform(
        train_df[FEATURE_COLUMNS]
    )

    X_validation = preprocessor.transform(
        validation_df[FEATURE_COLUMNS]
    )

    X_test = preprocessor.transform(
        test_df[FEATURE_COLUMNS]
    )

    y_train = train_df[TARGET_COLUMN].to_numpy(
        dtype=np.float32
    )

    y_validation = validation_df[
        TARGET_COLUMN
    ].to_numpy(dtype=np.float32)

    y_test = test_df[TARGET_COLUMN].to_numpy(
        dtype=np.float32
    )

    return (
        X_train.astype(np.float32),
        X_validation.astype(np.float32),
        X_test.astype(np.float32),
        y_train,
        y_validation,
        y_test,
        preprocessor
    )
