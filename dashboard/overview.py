"""Farm overview using the latest saved backend simulation."""
import pandas as pd
import streamlit as st

from dashboard.result_tables import LABELS, available_runs, daily_rows, plot_rows


def render_overview():
    st.title("Overview Dashboard")
    st.caption("Smart Irrigation and Crop Water Management System")
    results = st.session_state.get("simulation_results")
    runs = available_runs(results)
    if not runs:
        st.info("Go to Simulation Setup and run an irrigation simulation first.")
        return

    primary = results.get("primary_strategy", next(iter(runs)))
    keys = list(runs)
    selected = st.selectbox("Detailed results for", keys, index=keys.index(primary),
                            format_func=LABELS.get, key="overview_result_strategy")
    run = runs[selected]
    s, farm = run["summary"], run["scenario_summary"]
    st.caption(f"Last successful run · {LABELS[selected]} · {s['water_supply_mode'].title()} water supply")
    st.divider()

    st.subheader("Farm Overview")
    a, b, c, d = st.columns(4)
    a.metric("Scenario", s["scenario_name"])
    b.metric("Simulation Days", s["completed_days"])
    c.metric("Cultivated Area", f"{farm['cultivated_area_m2']:,.2f} m²")
    d.metric("Crop Zones", farm["number_of_zones"])

    st.subheader(f"Water Management — {LABELS[selected]}")
    a, b, c = st.columns(3)
    a.metric("Required Water", f"{s['total_required_water_l']:,.2f} L")
    b.metric("Allocated Water", f"{s['total_allocated_water_l']:,.2f} L")
    c.metric("Water Shortage", f"{s['total_water_shortage_l']:,.2f} L")
    a, b, c = st.columns(3)
    a.metric("Demand Coverage", f"{s['demand_coverage_pct']:.2f}%")
    b.metric("Last-day unused water" if s["water_supply_mode"] == "daily" else "Reservoir remaining",
             f"{s['remaining_water_l']:,.2f} L")
    c.metric("Final Soil Moisture", f"{s['final_average_soil_moisture_pct']:.2f}%")
    st.caption("Demand coverage measures fulfilment of this strategy's own recommendation; it is not a crop-health score.")

    comparison = results.get("comparison")
    if comparison is not None:
        st.divider()
        st.subheader("Conventional vs. Hybrid AI")
        a, b, c = st.columns(3)
        a.metric("Water Saved", f"{comparison['water_saved_l']:,.2f} L")
        pct = comparison["water_saving_pct"]
        b.metric("Water Reduction", "N/A" if pct is None else f"{pct:.2f}%")
        c.metric("Final Moisture Difference", f"{comparison['final_moisture_difference_pp']:+.2f} pp")
        st.caption("Differences are hybrid minus conventional for moisture and conventional minus hybrid for water saved. Reduced irrigation is not necessarily better crop hydration.")

    st.divider()
    daily = pd.DataFrame(daily_rows(runs))
    st.subheader("Daily Soil Moisture")
    st.line_chart(daily.pivot(index="Day", columns="Strategy", values="Average soil moisture (%)"),
                  x_label="Day", y_label="Average soil moisture (%)")
    st.subheader("Daily Water Allocation")
    st.line_chart(daily.pivot(index="Day", columns="Strategy", values="Allocated water (L)"),
                  x_label="Day", y_label="Allocated water (L)")

    st.divider()
    st.subheader(f"Daily Simulation Records — {LABELS[selected]}")
    selected_daily = pd.DataFrame(daily_rows({selected: run}))
    cols = ["Day", "Required water (L)", "Allocated water (L)", "Water shortage (L)",
            "Average soil moisture (%)", "Remaining water (L)"]
    st.dataframe(selected_daily[cols].round(4), hide_index=True, use_container_width=True)

    st.subheader(f"Crop Plot Results — {LABELS[selected]}")
    plot_df = pd.DataFrame(plot_rows({selected: run}))
    st.dataframe(plot_df.round(4), hide_index=True, use_container_width=True)
    st.download_button("Download All Plot Results (CSV)",
                       pd.DataFrame(plot_rows(runs)).to_csv(index=False).encode("utf-8"),
                       "irrigation_plot_results.csv", "text/csv")
