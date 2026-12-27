import streamlit as st

from config.settings import (
    SUPPORTED_CROPS,
    DEFAULT_SOIL_MOISTURE_PCT,
    DEFAULT_RAINFALL_MM,
    DEFAULT_TEMPERATURE_C,
    DEFAULT_HUMIDITY_PCT,
    DEFAULT_SIMULATION_DAYS,
    DEFAULT_WATER_SUPPLY_MODE,
    DEFAULT_SAMPLE_IRRIGATION_DEPTH_MM,
)

from modules.scenario_manager import ScenarioManager
from modules.multi_day_simulator import MultiDaySimulator


def render_simulation_setup():

    st.title("Simulation Setup")
    st.caption("Configure your farm scenario and run the irrigation simulation.")
    st.divider()

    with st.form("simulation_setup_form"):

        st.subheader("1. Farm Configuration")

        scenario_id = st.text_input(
            "Scenario ID",
            placeholder="Enter an ID from config/scenario_config.py",
            help="This must match a scenario ID supported by get_scenario_config()."
        )

        col1, col2 = st.columns(2)

        with col1:
            total_area = st.number_input(
                "Total Land Area (m²)",
                min_value=1.0,
                value=100.0,
                step=10.0
            )

        with col2:
            available_water = st.number_input(
                "Available Water Supply (L)",
                min_value=0.0,
                value=500.0,
                step=50.0
            )

        st.divider()
        st.subheader("2. Crop Configuration")

        selected_crops = st.multiselect(
            "Select crops to cultivate",
            options=list(SUPPORTED_CROPS),
            default=["Rice"] if "Rice" in SUPPORTED_CROPS else []
        )

        st.caption(
            "The selected crops will be assigned equal-sized plots "
            "using the total land area."
        )

        col3, col4 = st.columns(2)

        with col3:
            soil_moisture = st.number_input(
                "Initial Soil Moisture (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(DEFAULT_SOIL_MOISTURE_PCT)
            )

            rainfall = st.number_input(
                "Daily Rainfall (mm)",
                min_value=0.0,
                value=float(DEFAULT_RAINFALL_MM)
            )

        with col4:
            temperature = st.number_input(
                "Temperature (°C)",
                value=float(DEFAULT_TEMPERATURE_C)
            )

            humidity = st.number_input(
                "Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(DEFAULT_HUMIDITY_PCT)
            )

        st.divider()
        st.subheader("3. Simulation Settings")

        col5, col6 = st.columns(2)

        with col5:
            simulation_days = st.number_input(
                "Simulation Duration (days)",
                min_value=1,
                max_value=365,
                value=int(DEFAULT_SIMULATION_DAYS),
                step=1
            )

            water_mode = st.selectbox(
                "Water Supply Mode",
                options=["daily", "finite"],
                index=["daily", "finite"].index(
                    DEFAULT_WATER_SUPPLY_MODE
                )
            )

        with col6:
            irrigation_depth = st.number_input(
                "Irrigation Depth (mm)",
                min_value=0.0,
                value=float(DEFAULT_SAMPLE_IRRIGATION_DEPTH_MM),
                step=0.5
            )

        submitted = st.form_submit_button(
            "Run Simulation",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not scenario_id.strip():
            st.error("Please enter a scenario ID.")
            return

        if not selected_crops:
            st.error("Please select at least one crop.")
            return

        try:
            # Create the selected farming scenario.
            manager = ScenarioManager(
                scenario_id=scenario_id.strip(),
                total_area_m2=float(total_area),
                available_water_l=float(available_water)
            )

            # Divide the land equally among selected crops.
            plot_area = float(total_area) / len(selected_crops)

            for index, crop in enumerate(selected_crops, start=1):

                manager.add_crop_zone(
                    plot_id=f"P{index:03d}",
                    crop_type=crop,
                    plot_area_m2=plot_area,
                    soil_moisture_pct=float(soil_moisture),
                    rainfall_mm=float(rainfall),
                    temperature_c=float(temperature),
                    humidity_pct=float(humidity)
                )

            # Create and run the multi-day simulation.
            simulator = MultiDaySimulator(
                scenario_manager=manager,
                simulation_days=int(simulation_days),
                water_supply_mode=water_mode,
                irrigation_depth_mm=float(irrigation_depth)
            )

            history = simulator.run()
            summary = simulator.get_summary()

            # Store actual simulation outputs in Streamlit session state.
            st.session_state.simulation_config = {
                "scenario_id": scenario_id.strip(),
                "scenario_name": manager.scenario_name,
                "crops": selected_crops,
                "simulation_days": int(simulation_days),
                "water_supply_mode": water_mode
            }

            st.session_state.simulation_results = {
                "history": history,
                "summary": summary,
                "scenario_summary": manager.get_scenario_summary()
            }

            st.success("Simulation completed successfully!")

            st.subheader("Simulation Summary")

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Total Required Water",
                f"{summary['total_required_water_l']:,.2f} L"
            )

            metric2.metric(
                "Total Allocated Water",
                f"{summary['total_allocated_water_l']:,.2f} L"
            )

            metric3.metric(
                "Water Shortage",
                f"{summary['total_water_shortage_l']:,.2f} L"
            )

            st.info(
                "Open the Overview Dashboard to view the simulation charts "
                "and detailed results."
            )

        except Exception as error:
            st.error(f"Unable to run simulation: {error}")