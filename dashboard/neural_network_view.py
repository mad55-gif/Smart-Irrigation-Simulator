import streamlit as st


def render_neural_network():

    st.title("Neural Network")
    st.caption("Crop Water Requirement Prediction")
    st.divider()

    st.subheader("Neural Network Model Status")

    st.warning(
        "Neural network module is not implemented yet. "
        "The prediction model will be connected here once "
        "modules/neural_network.py is completed."
    )

    st.subheader("Expected Model Inputs")

    st.markdown("""
    The existing `CropPlot` data structure provides these inputs:

    - Crop type
    - Plot area (m²)
    - Soil moisture (%)
    - Rainfall (mm)
    - Temperature (°C)
    - Humidity (%)
    """)

    st.divider()

    st.subheader("Expected Model Output")

    st.markdown("""
    The shared `WaterPrediction` structure defines the prediction output:

    - Plot ID
    - Predicted water requirement (L)
    """)

    st.info(
        "No prediction results are displayed because the neural network "
        "has not been implemented or trained yet."
    )