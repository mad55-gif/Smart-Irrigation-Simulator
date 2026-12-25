
"""
Neural Network for irrigation-depth prediction.
"""

from pathlib import Path

import numpy as np
import tensorflow as tf

from modules.contracts import (
    CropPlot,
    WaterPrediction
)


RANDOM_SEED = 42

tf.keras.utils.set_random_seed(RANDOM_SEED)


def build_model(input_dimension):

    model = tf.keras.Sequential([
        tf.keras.layers.Input(
            shape=(input_dimension,)
        ),

        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(
            32,
            activation="relu"
        ),

        tf.keras.layers.Dense(
            16,
            activation="relu"
        ),

        tf.keras.layers.Dense(
            1,
            activation="relu"
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mse",
        metrics=["mae"]
    )

    return model


def train_model(
    X_train,
    y_train,
    X_validation,
    y_validation,
    epochs=100,
    batch_size=32
):

    model = build_model(
        X_train.shape[1]
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(
            X_validation,
            y_validation
        ),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=1
    )

    return model, history


def predict_irrigation_depth(
    model,
    preprocessor,
    plot: CropPlot
):

    """
    Predict irrigation depth in mm/day
    using the existing CropPlot contract.
    """

    input_data = {
        "Crop_Type": [plot.crop_type],
        "Temperature_C": [plot.temperature_c],
        "Humidity": [plot.humidity_pct],
        "Rainfall_mm": [plot.rainfall_mm]
    }

    import pandas as pd

    input_df = pd.DataFrame(input_data)

    processed = preprocessor.transform(
        input_df
    )

    predicted_depth_mm = float(
        model.predict(
            processed,
            verbose=0
        )[0][0]
    )

    predicted_depth_mm = max(
        0.0,
        predicted_depth_mm
    )

    return predicted_depth_mm


def predict_water(
    model,
    preprocessor,
    plot: CropPlot
) -> WaterPrediction:

    """
    Convert predicted irrigation depth into litres.

    1 mm of water over 1 m2 = 1 litre.
    """

    depth_mm = predict_irrigation_depth(
        model,
        preprocessor,
        plot
    )

    predicted_water_l = (
        depth_mm * plot.plot_area_m2
    )

    return WaterPrediction(
        plot_id=plot.plot_id,
        predicted_water_l=float(
            predicted_water_l
        )
    )


def save_model(model, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save(path)
