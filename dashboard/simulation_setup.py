"""Configure and run the existing backend from Streamlit."""
import streamlit as st

from config.settings import (
    DEFAULT_HUMIDITY_PCT,
    DEFAULT_RAINFALL_MM,
    DEFAULT_SAMPLE_IRRIGATION_DEPTH_MM,
    DEFAULT_SIMULATION_DAYS,
    DEFAULT_SOIL_MOISTURE_PCT,
    DEFAULT_TEMPERATURE_C,
    DEFAULT_WATER_SUPPLY_MODE,
    MAX_SIMULATION_DAYS,
    SUPPORTED_CROPS,
)
from modules.simulation_service import (
    SimulationConfig,
    get_scenario_options,
    run_simulation,
)


STRATEGY_LABELS = {
    "conventional": "Conventional irrigation",
    "hybrid": "Hybrid AI (NN + Fuzzy Logic + GA)",
    "compare": "Compare both strategies",
}


def render_simulation_setup():
    st.title("Simulation Setup")
    st.caption("Configure your farm scenario and run the irrigation simulation.")
    st.divider()

    st.subheader("1. Farm Configuration")
    scenarios = get_scenario_options()
    # Outside the form so selecting a preset immediately updates defaults.
    scenario_id = st.selectbox(
        "Farming scenario",
        options=list(scenarios),
        format_func=lambda key: scenarios[key]["name"],
        key="setup_scenario",
    )
    preset = scenarios[scenario_id]
    st.caption(preset["description"])

    with st.form("simulation_setup_form"):
        col1, col2 = st.columns(2)
        total_area = col1.number_input(
            "Total Land Area (m²)", min_value=0.1,
            value=float(preset["default_area_m2"]), step=10.0,
            key=f"setup_area_{scenario_id}",
        )
        available_water = col2.number_input(
            "Available Water Supply (L)", min_value=0.0,
            value=float(preset["default_water_l"]), step=50.0,
            key=f"setup_water_{scenario_id}",
        )

        st.divider()
        st.subheader("2. Crop Configuration")
        crops = st.multiselect(
            "Select crops to cultivate", options=list(SUPPORTED_CROPS),
            default=list(SUPPORTED_CROPS),
        )
        st.caption("Each selected crop receives an equal-sized plot.")

        col3, col4 = st.columns(2)
        soil_moisture = col3.number_input(
            "Initial Soil Moisture (%)", min_value=0.0, max_value=100.0,
            value=float(DEFAULT_SOIL_MOISTURE_PCT),
        )
        rainfall = col3.number_input(
            "Daily Rainfall (mm)", min_value=0.0,
            value=float(DEFAULT_RAINFALL_MM),
        )
        temperature = col4.number_input(
            "Temperature (°C)", min_value=-273.15,
            value=float(DEFAULT_TEMPERATURE_C),
        )
        humidity = col4.number_input(
            "Humidity (%)", min_value=0.0, max_value=100.0,
            value=float(DEFAULT_HUMIDITY_PCT),
        )

        st.divider()
        st.subheader("3. Simulation Settings")
        col5, col6 = st.columns(2)
        days = col5.number_input(
            "Simulation Duration (days)", min_value=1,
            max_value=MAX_SIMULATION_DAYS,
            value=DEFAULT_SIMULATION_DAYS, step=1,
        )
        water_modes = ["daily", "finite"]
        water_mode = col5.selectbox(
            "Water Supply Mode", options=water_modes,
            index=water_modes.index(DEFAULT_WATER_SUPPLY_MODE),
            help="Daily: replenished each day. Finite: one shared reservoir.",
        )
        depth = col6.number_input(
            "Conventional Irrigation Depth (mm/day)", min_value=0.0,
            value=float(DEFAULT_SAMPLE_IRRIGATION_DEPTH_MM), step=0.5,
            help="Only used by the conventional strategy.",
        )
        strategy = col6.selectbox(
            "Irrigation Strategy", options=list(STRATEGY_LABELS),
            index=2, format_func=STRATEGY_LABELS.get,
        )
        st.caption("Hybrid and comparison runs use the trained model and GA; longer simulations may take time.")
        submitted = st.form_submit_button("Run Simulation", type="primary", use_container_width=True)

    if submitted:
        # Retain a previous successful run if a subsequent submission fails.
        try:
            config = SimulationConfig(
                scenario_id=scenario_id, total_area_m2=float(total_area),
                available_water_l=float(available_water), crop_types=tuple(crops),
                soil_moisture_pct=float(soil_moisture), rainfall_mm=float(rainfall),
                temperature_c=float(temperature), humidity_pct=float(humidity),
                simulation_days=int(days), water_supply_mode=water_mode,
                irrigation_depth_mm=float(depth), strategy=strategy,
            )
            with st.spinner("Running irrigation simulation..."):
                results = run_simulation(config)
            st.session_state.simulation_config = {
                **results["config"],
                "scenario_name": results["summary"]["scenario_name"],
                "crops": list(config.crop_types),
            }
            st.session_state.simulation_results = results
            st.success("Simulation completed successfully!")
        except Exception as error:
            st.error(f"Unable to run simulation: {error}")
            if st.session_state.get("simulation_results") is not None:
                st.info("The previous successful results remain available.")
            return

    results = st.session_state.get("simulation_results")
    if not results:
        return

    st.divider()
    st.subheader("Last Successful Simulation")
    summary = results["summary"]
    primary = results.get("primary_strategy", summary.get("irrigation_strategy", "conventional"))
    st.caption(f"{summary['scenario_name']} · {summary['completed_days']} days · {STRATEGY_LABELS[primary]}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Required Water", f"{summary['total_required_water_l']:,.2f} L")
    c2.metric("Allocated Water", f"{summary['total_allocated_water_l']:,.2f} L")
    c3.metric("Water Shortage", f"{summary['total_water_shortage_l']:,.2f} L")

    comparison = results.get("comparison")
    if comparison is not None:
        st.subheader("Conventional vs. Hybrid AI")
        c1, c2, c3 = st.columns(3)
        c1.metric("Conventional water used", f"{comparison['conventional_water_used_l']:,.2f} L")
        c2.metric("Hybrid water used", f"{comparison['hybrid_water_used_l']:,.2f} L")
        pct = comparison["water_saving_pct"]
        c3.metric("Water saved", f"{comparison['water_saved_l']:,.2f} L",
                  delta=None if pct is None else f"{pct:.2f}%")
        c1, c2 = st.columns(2)
        c1.metric("Conventional final soil moisture", f"{comparison['conventional_final_moisture_pct']:.2f}%")
        c2.metric("Hybrid final soil moisture", f"{comparison['hybrid_final_moisture_pct']:.2f}%")
        st.caption("Lower water usage alone is not proof of better irrigation. Also consider soil moisture, unmet evapotranspiration and drainage.")
        st.info("Open Overview Dashboard or Performance Analysis to compare both saved strategies and export the results.")
    else:
        st.info("Open Overview Dashboard to explore the simulation charts and plot results.")
