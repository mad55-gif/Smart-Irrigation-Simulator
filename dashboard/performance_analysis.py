"""Compare live simulations without rerunning the AI pipeline."""
import pandas as pd
import streamlit as st

from dashboard.result_tables import available_runs, daily_rows, summary_rows, plot_rows


def render_performance_analysis():
    st.title("Performance Analysis")
    st.caption("Latest successful irrigation simulation")
    results = st.session_state.get("simulation_results")
    runs = available_runs(results)
    if not runs:
        st.info("Run a simulation under Simulation Setup first.")
        return

    summaries = pd.DataFrame(summary_rows(runs))
    daily = pd.DataFrame(daily_rows(runs))
    comparison = results.get("comparison")
    s = results["summary"]
    st.caption(f"{s['scenario_name']} · {s['completed_days']} days · {s['water_supply_mode']} supply mode")
    if comparison is not None:
        st.subheader("Strategy Comparison")
        a, b, c = st.columns(3)
        a.metric("Conventional Water Used", f"{comparison['conventional_water_used_l']:,.2f} L")
        b.metric("Hybrid Water Used", f"{comparison['hybrid_water_used_l']:,.2f} L")
        pct = comparison["water_saving_pct"]
        c.metric("Water Saved", f"{comparison['water_saved_l']:,.2f} L",
                 delta=None if pct is None else f"{pct:+.2f}%")
        a, b = st.columns(2)
        a.metric("Conventional Final Soil Moisture", f"{comparison['conventional_final_moisture_pct']:.2f}%")
        b.metric("Hybrid Final Soil Moisture", f"{comparison['hybrid_final_moisture_pct']:.2f}%",
                 delta=f"{comparison['final_moisture_difference_pp']:+.2f} pp",
                 delta_color="off")
        if comparison["final_moisture_difference_pp"] < 0:
            st.warning("Hybrid irrigation ended with lower average soil moisture. Review unmet evapotranspiration and drainage before interpreting the water reduction.")
        else:
            st.info("Review soil moisture, unmet evapotranspiration and drainage together with water usage.")
    else:
        st.info("Select Compare both strategies in Simulation Setup to run a paired comparison.")

    st.subheader("Water Use by Strategy")
    st.bar_chart(summaries.set_index("Strategy")[["Allocated water (L)", "Unused water across run (L)"]],
                 stack=False, y_label="Water volume (L)")
    st.subheader("Water Management Summary")
    fields = ["Strategy", "Water supplied (L)", "Required water (L)", "Allocated water (L)",
              "Water shortage (L)", "Demand coverage (%)", "Unused water across run (L)",
              "Last-day remaining water (L)", "Final soil moisture (%)"]
    st.dataframe(summaries[fields].round(4), use_container_width=True, hide_index=True)
    st.caption("Daily supply is replenished each day. Last-day remaining water is not the cumulative unused supply. Coverage is relative to each strategy's own demand.")

    st.divider()
    st.subheader("Daily Water Allocation")
    st.line_chart(daily.pivot(index="Day", columns="Strategy", values="Allocated water (L)"),
                  x_label="Day", y_label="Allocated water (L)")
    st.subheader("Soil Moisture Over Time")
    st.line_chart(daily.pivot(index="Day", columns="Strategy", values="Average soil moisture (%)"),
                  x_label="Day", y_label="Average soil moisture (%)")
    st.subheader("Cumulative Irrigation")
    cumulative = daily.pivot(index="Day", columns="Strategy", values="Allocated water (L)").sort_index().cumsum()
    st.line_chart(cumulative, x_label="Day", y_label="Cumulative water (L)")

    st.divider()
    st.subheader("Soil Water Balance")
    fields = ["Strategy", "Effective irrigation (L)", "Effective rainfall (L)",
              "Evapotranspiration (L)", "Unmet ET (L)", "Drainage (L)",
              "Irrigation loss (L)", "Rainfall loss (L)"]
    st.dataframe(summaries[fields].round(4), use_container_width=True, hide_index=True)
    st.bar_chart(summaries.set_index("Strategy")[["Unmet ET (L)", "Drainage (L)"]],
                 stack=False, y_label="Water volume (L)")
    st.caption("Unmet ET estimates potential water stress in the simulation, rather than measured crop yield or plant health.")

    st.subheader("Daily Performance Records")
    st.dataframe(daily.round(4), hide_index=True, use_container_width=True)

    st.subheader("Export Results")
    a, b, c = st.columns(3)
    a.download_button("Download Summary CSV", summaries.to_csv(index=False).encode("utf-8"),
                      "irrigation_summary.csv", "text/csv")
    b.download_button("Download Daily CSV", daily.to_csv(index=False).encode("utf-8"),
                      "irrigation_daily.csv", "text/csv")
    c.download_button("Download Plot CSV", pd.DataFrame(plot_rows(runs)).to_csv(index=False).encode("utf-8"),
                      "irrigation_plots.csv", "text/csv")
