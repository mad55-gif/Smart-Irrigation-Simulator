import streamlit as st
import pandas as pd


def render_overview():

    st.title("Overview Dashboard")
    st.caption("Smart Irrigation and Crop Water Management System")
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
    scenario_summary = results["scenario_summary"]

    st.subheader("Farm Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Scenario",
        summary["scenario_name"]
    )

    col2.metric(
        "Simulation Days",
        summary["completed_days"]
    )

    col3.metric(
        "Cultivated Area",
        f"{scenario_summary['cultivated_area_m2']:,.2f} m²"
    )

    col4.metric(
        "Number of Crop Zones",
        scenario_summary["number_of_zones"]
    )

    st.divider()
    st.subheader("Water Management")

    col5, col6, col7 = st.columns(3)

    col5.metric(
        "Water Required",
        f"{summary['total_required_water_l']:,.2f} L"
    )

    col6.metric(
        "Water Allocated",
        f"{summary['total_allocated_water_l']:,.2f} L"
    )

    col7.metric(
        "Water Shortage",
        f"{summary['total_water_shortage_l']:,.2f} L"
    )

    col8, col9 = st.columns(2)

    col8.metric(
        "Demand Coverage",
        f"{summary['demand_coverage_pct']:.2f}%"
    )

    col9.metric(
        "Remaining Water",
        f"{summary['remaining_water_l']:,.2f} L"
    )

    st.divider()
    st.subheader("Daily Soil Moisture")

    daily_data = []

    for day_result in history:
        daily_data.append({
            "Day": day_result.day,
            "Average Soil Moisture (%)":
                day_result.average_soil_moisture_pct
        })

    daily_df = pd.DataFrame(daily_data)

    st.line_chart(
        daily_df.set_index("Day"),
        y="Average Soil Moisture (%)"
    )

    st.divider()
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
        water_df.set_index("Day"),
        y=[
            "Required Water (L)",
            "Allocated Water (L)",
            "Water Shortage (L)"
        ]
    )

    st.divider()
    st.subheader("Daily Simulation Records")

    st.dataframe(
        water_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()
    st.subheader("Crop Plot Results")

    plot_data = []

    for day_result in history:
        for plot in day_result.plot_results:

            plot_data.append({
                "Day": plot.day,
                "Plot ID": plot.plot_id,
                "Crop": plot.crop_type,
                "Plot Area (m²)": plot.plot_area_m2,
                "Rainfall (mm)": plot.rainfall_mm,
                "Required Water (L)": plot.required_water_l,
                "Allocated Water (L)": plot.allocated_water_l,
                "Water Shortage (L)": plot.water_shortage_l,
                "Soil Moisture Before (%)":
                    plot.soil_moisture_before_pct,
                "Soil Moisture After (%)":
                    plot.soil_moisture_after_pct
            })

    plot_df = pd.DataFrame(plot_data)

    st.dataframe(
        plot_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = plot_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Plot Results (CSV)",
        data=csv_data,
        file_name="irrigation_simulation_results.csv",
        mime="text/csv"
    )