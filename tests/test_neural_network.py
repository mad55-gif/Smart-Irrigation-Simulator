
import joblib
import numpy as np
import tensorflow as tf

from pathlib import Path

from modules.contracts import CropPlot, WaterPrediction
from modules.neural_network import predict_water


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "water_prediction.keras"
PREPROCESSOR_PATH = (
    ROOT / "models" / "water_preprocessor.joblib"
)


def load_trained_model():

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    preprocessor = joblib.load(
        PREPROCESSOR_PATH
    )

    return model, preprocessor


def test_prediction_returns_water_prediction():

    model, preprocessor = load_trained_model()

    plot = CropPlot(
        plot_id="P001",
        crop_type="Rice",
        plot_area_m2=100,
        soil_moisture_pct=35,
        rainfall_mm=2,
        temperature_c=30,
        humidity_pct=70
    )

    result = predict_water(
        model,
        preprocessor,
        plot
    )

    assert isinstance(result, WaterPrediction)
    assert result.plot_id == "P001"
    assert result.predicted_water_l >= 0


def test_larger_area_requires_proportionally_more_water():

    model, preprocessor = load_trained_model()

    plot_small = CropPlot(
        plot_id="P002",
        crop_type="Rice",
        plot_area_m2=100,
        soil_moisture_pct=35,
        rainfall_mm=2,
        temperature_c=30,
        humidity_pct=70
    )

    plot_large = CropPlot(
        plot_id="P003",
        crop_type="Rice",
        plot_area_m2=200,
        soil_moisture_pct=35,
        rainfall_mm=2,
        temperature_c=30,
        humidity_pct=70
    )

    result_small = predict_water(
        model,
        preprocessor,
        plot_small
    )

    result_large = predict_water(
        model,
        preprocessor,
        plot_large
    )

    assert np.isclose(
        result_large.predicted_water_l,
        result_small.predicted_water_l * 2,
        rtol=1e-5,
        atol=1e-5
    )
