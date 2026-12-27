"""Display the trained model metadata and actual saved hybrid predictions."""
import pandas as pd
import streamlit as st

from dashboard.ai_result_tables import hybrid_run, model_information, prediction_rows


def render_neural_network():
    st.title("Neural Network")
    st.caption("Crop water requirement prediction")
    info = model_information()
    metrics = info["metrics"]
    if info["artifacts_present"]:
        st.success("Trained model and preprocessor files are available.")
    else:
        st.warning("Model or preprocessor file is missing. Check the models directory.")

    st.subheader("Recorded Model Evaluation")
    if all(k in metrics for k in ("MAE_mm", "RMSE_mm", "R2")):
        a, b, c = st.columns(3)
        a.metric("MAE", f"{metrics['MAE_mm']:.3f} mm")
        b.metric("RMSE", f"{metrics['RMSE_mm']:.3f} mm")
        c.metric("R²", f"{metrics['R2']:.4f}")
        st.caption("Saved evaluation metrics, not recalculated on this page. Targets are FAO-based estimates using NASA POWER climate data, not measured irrigation volumes.")
    else:
        st.info("Saved model evaluation metrics are unavailable.")

    count_keys = ("training_records", "validation_records", "testing_records")
    if all(k in metrics for k in count_keys):
        st.subheader("Dataset Split")
        a, b, c = st.columns(3)
        a.metric("Training", f"{metrics[count_keys[0]]:,}")
        b.metric("Validation", f"{metrics[count_keys[1]]:,}")
        c.metric("Testing", f"{metrics[count_keys[2]]:,}")

    with st.expander("Model inputs and outputs"):
        st.markdown(
            "**Direct model inputs:** crop type, temperature (°C), relative humidity (%) and daily rainfall (mm). "
            "The model predicts irrigation depth in mm/day. Plot area converts depth to litres; "
            "soil moisture is used by the downstream fuzzy controller, not the neural model."
        )

    st.divider()
    st.subheader("Predictions from the Latest Hybrid Simulation")
    run = hybrid_run(st.session_state.get("simulation_results"))
    rows = prediction_rows(run)
    if not rows:
        st.info("Run Hybrid AI or Compare both strategies in Simulation Setup to display actual predictions.")
        return

    df = pd.DataFrame(rows)
    s = run["summary"]
    st.caption(f"{s['scenario_name']} · {s['completed_days']} days · saved simulation results")
    a, b, c = st.columns(3)
    a.metric("Total NN prediction", f"{df['NN predicted water (L)'].sum():,.2f} L")
    b.metric("Total fuzzy recommendation", f"{df['Fuzzy recommended water (L)'].sum():,.2f} L")
    c.metric("Total applied allocation", f"{df['GA allocated water (L)'].sum():,.2f} L")
    st.subheader("Daily Predicted Water by Crop")
    daily = df.pivot_table(index="Day", columns="Crop", values="NN predicted water (L)", aggfunc="sum")
    st.line_chart(daily, x_label="Day", y_label="Predicted water (L)")
    st.subheader("Per-Plot Neural Network Predictions")
    day = st.selectbox("Simulation day", sorted(df["Day"].unique()), key="nn_result_day")
    selected = df[df["Day"] == day]
    st.bar_chart(selected.set_index("Plot ID")["Predicted irrigation (mm/day)"],
                 y_label="Predicted irrigation (mm/day)")
    st.dataframe(selected.round(4), use_container_width=True, hide_index=True)
    st.download_button("Download All Predictions (CSV)",
                       df.to_csv(index=False).encode("utf-8"),
                       "neural_network_predictions.csv", "text/csv")
