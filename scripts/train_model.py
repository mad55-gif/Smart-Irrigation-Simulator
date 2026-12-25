
"""
Train and evaluate the irrigation Neural Network.
"""

from pathlib import Path
import sys
import json

# Add project root to Python import path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from modules.preprocessing import (
    load_dataset,
    split_by_date,
    prepare_features
)

from modules.neural_network import (
    train_model,
    save_model
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "irrigation_training_data.csv"
)

MODEL_DIR = ROOT / "models"

MODEL_PATH = MODEL_DIR / "water_prediction.keras"

PREPROCESSOR_PATH = (
    MODEL_DIR / "water_preprocessor.joblib"
)

METRICS_PATH = (
    MODEL_DIR / "model_metrics.json"
)

RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.keras.utils.set_random_seed(RANDOM_SEED)


def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading dataset...")

    df = load_dataset(DATA_PATH)

    print("Dataset shape:", df.shape)

    print("\nSplitting dataset by date...")

    train_df, validation_df, test_df = (
        split_by_date(df)
    )

    print("Training records:", len(train_df))
    print("Validation records:", len(validation_df))
    print("Testing records:", len(test_df))

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        preprocessor
    ) = prepare_features(
        train_df,
        validation_df,
        test_df
    )

    print("\nTraining Neural Network...")

    model, history = train_model(
        X_train,
        y_train,
        X_validation,
        y_validation,
        epochs=100,
        batch_size=32
    )

    print("\nEvaluating test dataset...")

    predictions = model.predict(
        X_test,
        verbose=0
    ).flatten()

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    metrics = {
        "MAE_mm": float(mae),
        "RMSE_mm": float(rmse),
        "R2": float(r2),
        "training_records": int(len(train_df)),
        "validation_records": int(len(validation_df)),
        "testing_records": int(len(test_df)),
        "unique_training_dates": int(
            train_df["Date"].nunique()
        ),
        "unique_validation_dates": int(
            validation_df["Date"].nunique()
        ),
        "unique_testing_dates": int(
            test_df["Date"].nunique()
        )
    }

    print("\nMODEL PERFORMANCE")
    print("-------------------------")
    print(f"MAE:  {mae:.4f} mm/day")
    print(f"RMSE: {rmse:.4f} mm/day")
    print(f"R2:   {r2:.4f}")

    print("\nSaving model...")

    save_model(
        model,
        MODEL_PATH
    )

    joblib.dump(
        preprocessor,
        PREPROCESSOR_PATH
    )

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nTraining completed!")

    print("Model:", MODEL_PATH)
    print("Preprocessor:", PREPROCESSOR_PATH)
    print("Metrics:", METRICS_PATH)


if __name__ == "__main__":
    main()
