import streamlit as st
import pandas as pd
import numpy as np

from dashboard.ai_result_tables import fuzzy_plot_rows, hybrid_run
from modules.fuzzy_logic import FuzzyIrrigationController
from modules.contracts import CropPlot, WaterPrediction
from config.fuzzy_config import (
    SOIL_MOISTURE_MFS,
    DEMAND_MM_MFS,
    PRIORITY_SCORE_MFS,
    WATER_FACTOR_MFS,
    FUZZY_RULES,
)
from config.settings import SUPPORTED_CROPS


# ==========================================
# FUZZY LOGIC DASHBOARD
# ==========================================

def render_fuzzy_logic():

    st.title("Fuzzy Logic")
    st.caption(
        "Mamdani Fuzzy Inference System for Irrigation Decision-Making"
    )
    st.divider()

    st.success(
        "Fuzzy Logic backend successfully implemented."
    )

    st.info(
        "The Fuzzy Logic module is integrated into the Hybrid AI pipeline "
        "(Neural Network → Fuzzy Logic → Genetic Algorithm). This page shows "
        "live Fuzzy Logic decisions from the latest Hybrid AI simulation "
        "followed by an interactive sandbox for testing individual inputs."
    )

    # Initialise controller
    @st.cache_resource
    def get_controller():
        return FuzzyIrrigationController()

    controller = get_controller()

    # ==========================================
    # LIVE HYBRID AI SIMULATION RESULTS
    # ==========================================

    st.subheader("Live Decisions from the Latest Hybrid Simulation")

    run = hybrid_run(st.session_state.get("simulation_results"))
    live_rows = fuzzy_plot_rows(run)

    if not live_rows:
        st.info(
            "Run Hybrid AI or Compare both strategies in Simulation Setup "
            "to display actual Fuzzy Logic decisions from the pipeline."
        )
    else:
        live_df = pd.DataFrame(live_rows)
        summary = run["summary"]

        st.caption(
            f"{summary['scenario_name']} · {summary['completed_days']} days "
            "· saved simulation results (NN prediction → Fuzzy Logic decision)"
        )

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Total NN prediction",
            f"{live_df['NN predicted water (L)'].sum():,.2f} L",
        )
        m2.metric(
            "Total fuzzy recommendation",
            f"{live_df['Fuzzy recommended water (L)'].sum():,.2f} L",
        )
        m3.metric(
            "Mean priority score",
            f"{live_df['Priority score'].mean():.2f}/100",
        )

        st.markdown("**Daily Priority Score by Crop**")
        daily_priority = live_df.pivot_table(
            index="Day",
            columns="Crop",
            values="Priority score",
            aggfunc="mean",
        )
        st.line_chart(
            daily_priority,
            x_label="Day",
            y_label="Priority score (0–100)",
        )

        st.markdown("**Per-Plot Fuzzy Decisions**")
        selected_day = st.selectbox(
            "Simulation day",
            sorted(live_df["Day"].unique()),
            key="fuzzy_result_day",
        )
        selected_df = live_df[live_df["Day"] == selected_day]

        st.bar_chart(
            selected_df.set_index("Plot ID")[
                ["NN predicted water (L)", "Fuzzy recommended water (L)"]
            ],
            stack=False,
            y_label="Water volume (L)",
        )
        st.dataframe(
            selected_df.round(4),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download All Fuzzy Decisions (CSV)",
            live_df.to_csv(index=False).encode("utf-8"),
            "fuzzy_logic_decisions.csv",
            "text/csv",
        )

    st.divider()

    # ==========================================
    # MODULE OVERVIEW
    # ==========================================

    st.subheader("1. Fuzzy Logic Overview (Interactive Sandbox)")

    col1, col2, col3 = st.columns(3)

    col1.metric("Inference Method", "Mamdani")
    col2.metric("Number of Rules", len(FUZZY_RULES))
    col3.metric("Defuzzification", "Centroid")

    st.markdown("""
    The Fuzzy Logic module evaluates soil moisture and crop water demand
    to determine irrigation priority and recommended water volume.

    The system uses linguistic variables, membership functions and
    IF-THEN rules to produce an irrigation decision.
    """)

    st.divider()

    # ==========================================
    # INPUT CONFIGURATION
    # ==========================================

    st.subheader("2. Simulation Input")

    st.caption(
        "Adjust the following parameters to test the fuzzy inference system."
    )

    col1, col2 = st.columns(2)

    with col1:

        crop_type = st.selectbox(
            "Crop Type",
            options=list(SUPPORTED_CROPS)
        )

        plot_area = st.number_input(
            "Plot Area (m²)",
            min_value=0.1,
            max_value=10000.0,
            value=10.0,
            step=1.0
        )

        soil_moisture = st.slider(
            "Soil Moisture (%)",
            min_value=0.0,
            max_value=100.0,
            value=30.0,
            step=0.5
        )

    with col2:

        demand_mm = st.slider(
            "Crop Water Demand (mm/day)",
            min_value=0.0,
            max_value=15.0,
            value=5.0,
            step=0.1
        )

        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            value=0.0,
            step=0.5
        )

        temperature = st.number_input(
            "Temperature (°C)",
            value=30.0,
            step=1.0
        )

    # Water demand in mm/day is converted to litres.
    predicted_water_l = demand_mm * plot_area

    st.info(
        f"Calculated water demand: {predicted_water_l:,.2f} L/day"
    )

    # ==========================================
    # FUZZY INFERENCE
    # ==========================================

    crop_plot = CropPlot(
        plot_id="FUZZY_TEST",
        crop_type=crop_type,
        plot_area_m2=float(plot_area),
        soil_moisture_pct=float(soil_moisture),
        rainfall_mm=float(rainfall),
        temperature_c=float(temperature),
        humidity_pct=70.0
    )

    water_prediction = WaterPrediction(
        plot_id="FUZZY_TEST",
        predicted_water_l=float(predicted_water_l)
    )

    try:

        details = controller.evaluate_with_details(
            crop_plot,
            water_prediction
        )

        decision = details["decision"]

    except Exception as error:

        st.error(f"Fuzzy inference failed: {error}")
        return

    st.divider()

    # ==========================================
    # IRRIGATION DECISION
    # ==========================================

    st.subheader("3. Irrigation Decision")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Priority Score",
        f"{decision.priority_score:.2f}/100"
    )

    col2.metric(
        "Priority Level",
        decision.priority_level
    )

    col3.metric(
        "Recommended Water",
        f"{decision.recommended_water_l:,.2f} L"
    )

    st.progress(
        min(max(decision.priority_score / 100, 0.0), 1.0)
    )

    if decision.priority_level == "High":

        st.error(
            "High irrigation priority. The crop requires urgent attention."
        )

    elif decision.priority_level == "Medium":

        st.warning(
            "Medium irrigation priority. Monitor the crop water condition."
        )

    else:

        st.success(
            "Low irrigation priority. Immediate irrigation demand is low."
        )

    # ==========================================
    # FUZZIFICATION RESULTS
    # ==========================================

    st.divider()

    st.subheader("4. Fuzzification Results")

    st.markdown("""
    Fuzzification converts numerical inputs into membership degrees
    between 0 and 1 for each linguistic category.
    """)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Soil Moisture Membership**")

        soil_df = pd.DataFrame({
            "Category": list(details["soil_memberships"].keys()),
            "Membership Degree": list(
                details["soil_memberships"].values()
            )
        })

        st.dataframe(
            soil_df,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            soil_df.set_index("Category")
        )

    with col2:

        st.markdown("**Water Demand Membership**")

        demand_df = pd.DataFrame({
            "Category": list(details["demand_memberships"].keys()),
            "Membership Degree": list(
                details["demand_memberships"].values()
            )
        })

        st.dataframe(
            demand_df,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            demand_df.set_index("Category")
        )

    # ==========================================
    # MEMBERSHIP FUNCTION VISUALISATIONS
    # ==========================================

    st.divider()

    st.subheader("5. Membership Functions")

    st.caption(
        "Visual representation of the input and output fuzzy sets."
    )

    def membership_dataframe(variable, definitions):

        data = {
            "Value": variable.universe
        }

        for term in definitions:

            data[term.title()] = variable[term].mf

        return pd.DataFrame(data).set_index("Value")

    st.markdown("**Input 1: Soil Moisture (%)**")

    soil_membership_df = membership_dataframe(
        controller.soil_moisture,
        SOIL_MOISTURE_MFS
    )

    st.line_chart(
        soil_membership_df,
        x_label="Soil Moisture (%)",
        y_label="Membership Degree"
    )

    st.markdown("**Input 2: Water Demand (mm/day)**")

    demand_membership_df = membership_dataframe(
        controller.demand_mm,
        DEMAND_MM_MFS
    )

    st.line_chart(
        demand_membership_df,
        x_label="Water Demand (mm/day)",
        y_label="Membership Degree"
    )

    st.markdown("**Output 1: Irrigation Priority Score**")

    priority_membership_df = membership_dataframe(
        controller.priority_score,
        PRIORITY_SCORE_MFS
    )

    st.line_chart(
        priority_membership_df,
        x_label="Priority Score",
        y_label="Membership Degree"
    )

    st.markdown("**Output 2: Water Recommendation Factor**")

    water_membership_df = membership_dataframe(
        controller.water_factor,
        WATER_FACTOR_MFS
    )

    st.line_chart(
        water_membership_df,
        x_label="Water Factor",
        y_label="Membership Degree"
    )

    # ==========================================
    # FUZZY RULE BASE
    # ==========================================

    st.divider()

    st.subheader("6. Fuzzy Rule Base")

    st.markdown("""
    The Mamdani inference system uses nine IF-THEN rules
    to determine irrigation priority and water recommendation.
    """)

    rule_data = []

    for rule_id, soil, demand, priority, water in FUZZY_RULES:

        rule_data.append({
            "Rule": rule_id,
            "Soil Moisture": soil.title(),
            "Water Demand": demand.title(),
            "Priority Output": priority.title(),
            "Water Factor": water.title()
        })

    rule_df = pd.DataFrame(rule_data)

    st.dataframe(
        rule_df,
        use_container_width=True,
        hide_index=True
    )

    # ==========================================
    # DEFUZZIFICATION RESULTS
    # ==========================================

    st.divider()

    st.subheader("7. Defuzzification Results")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Crisp Priority Score**")

        st.metric(
            "Final Priority",
            f"{decision.priority_score:.2f}"
        )

        st.caption(
            "The centroid method converts the aggregated fuzzy output "
            "into a numerical priority score."
        )

    with col2:

        st.markdown("**Water Recommendation**")

        st.metric(
            "Recommended Water Volume",
            f"{decision.recommended_water_l:,.2f} L"
        )

        st.caption(
            "The water factor is applied to the predicted water demand."
        )

    st.divider()

    # ==========================================
    # FINAL SUMMARY
    # ==========================================

    st.subheader("8. Irrigation Analysis Summary")

    summary_data = {
        "Parameter": [
            "Crop Type",
            "Plot ID",
            "Plot Area",
            "Soil Moisture",
            "Water Demand",
            "Predicted Water",
            "Priority Score",
            "Priority Level",
            "Recommended Water"
        ],
        "Result": [
            crop_type,
            "FUZZY_TEST",
            f"{plot_area:.2f} m²",
            f"{soil_moisture:.2f}%",
            f"{demand_mm:.2f} mm/day",
            f"{predicted_water_l:.2f} L",
            f"{decision.priority_score:.2f}",
            decision.priority_level,
            f"{decision.recommended_water_l:.2f} L"
        ]
    }

    st.dataframe(
        pd.DataFrame(summary_data),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Smart Irrigation Simulator | Fuzzy Logic Module"
    )

