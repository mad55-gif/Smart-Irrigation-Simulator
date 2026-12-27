
import streamlit as st
import pandas as pd


def render_performance_analysis():

    st.title("Performance Analysis")
    st.caption("Analysis of Irrigation Simulation Results")
    st.divider()

    results = st.session_state.get("simulation_results")

    if not results:
        st.info(
            "No simulation results available yet. "
            "Go to Simulation Setup and run a simulation first."
        )
        return

    history = results["history"]
    summary = results["summary"]

    # ==========================================
    # WATER MANAGEMENT PERFORMANCE
    # ==========================================

    st.subheader("Water Management Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Required Water",
        f"{summary['total_required_water_l']:,.2f} L"
    )

    col2.metric(
        "Total Allocated Water",
        f"{summary['total_allocated_water_l']:,.2f} L"
    )

    col3.metric(
        "Total Water Shortage",
        f"{summary['total_water_shortage_l']:,.2f} L"
    )

    col4, col5 = st.columns(2)

    col4.metric(
        "Demand Coverage",
        f"{summary['demand_coverage_pct']:.2f}%"
    )

    col5.metric(
        "Remaining Water",
        f"{summary['remaining_water_l']:,.2f} L"
    )

    st.divider()

    # ==========================================
    # DAILY WATER COMPARISON
    # ==========================================

    st.subheader("Daily Water Usage")

    water_data = []

    for day_result in history:
        water_data.append({
            "Day": day_result.day,
            "Required Water (L)": day_result.required_water_l,
            "Allocated Water (L)": day_result.allocated_water_l,
            "Water Shortage (L)": day_result.water_shortage_l
        })

    water_df = pd.DataFrame(water_data)

    st.line_chart(
        water_df.set_index("Day")
    )

    st.divider()

    # ==========================================
    # SOIL MOISTURE ANALYSIS
    # ==========================================

    st.subheader("Daily Soil Moisture")

    moisture_data = []

    for day_result in history:
        moisture_data.append({
            "Day": day_result.day,
            "Average Soil Moisture (%)":
                day_result.average_soil_moisture_pct
        })

    moisture_df = pd.DataFrame(moisture_data)

    st.line_chart(
        moisture_df.set_index("Day")
    )

    st.divider()

    # ==========================================
    # DAILY PERFORMANCE RECORDS
    # ==========================================

    st.subheader("Daily Performance Records")

    st.dataframe(
        water_df,
        use_container_width=True,
        hide_index=True
    )

    # ==========================================
    # CSV EXPORT
    # ==========================================

    st.divider()

    st.subheader("Export Simulation Data")

    csv_data = water_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Performance Report (CSV)",
        data=csv_data,
        file_name="irrigation_performance_report.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.caption(
        "Note: These results represent the current simulation output. "
        "A conventional-versus-hybrid AI comparison requires separate "
        "results from both approaches."
    )
