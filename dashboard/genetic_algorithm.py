"""Display actual GA configuration, allocation and convergence telemetry."""
import pandas as pd
import streamlit as st

from config.ga_config import (
    DEFAULT_NUM_GENERATIONS, DEFAULT_POPULATION_SIZE, DEFAULT_NUM_PARENTS_MATING,
    DEFAULT_KEEP_ELITISM, DEFAULT_TOURNAMENT_K, DEFAULT_CROSSOVER_PROBABILITY,
    DEFAULT_MUTATION_PROBABILITY, DEFAULT_RANDOM_SEED,
    SATISFACTION_WEIGHT, UTILIZATION_WEIGHT,
)
from dashboard.ai_result_tables import (
    hybrid_run, ga_daily_rows, ga_convergence_rows, ga_plot_rows,
)


def render_genetic_algorithm():
    st.title("Genetic Algorithm")
    st.caption("Optimisation of irrigation water allocation")

    st.subheader("Default Optimisation Configuration")
    a, b, c, d = st.columns(4)
    a.metric("Population Size", DEFAULT_POPULATION_SIZE)
    b.metric("Maximum Generations", DEFAULT_NUM_GENERATIONS)
    c.metric("Crossover Probability", f"{DEFAULT_CROSSOVER_PROBABILITY:.0%}")
    d.metric("Mutation Probability", f"{DEFAULT_MUTATION_PROBABILITY:.0%}")
    with st.expander("Additional parameters and fitness objective"):
        st.write({
            "Parents per generation": DEFAULT_NUM_PARENTS_MATING,
            "Elite solutions": DEFAULT_KEEP_ELITISM,
            "Tournament size": DEFAULT_TOURNAMENT_K,
            "Random seed": DEFAULT_RANDOM_SEED,
            "Satisfaction weight": SATISFACTION_WEIGHT,
            "Utilisation weight": UTILIZATION_WEIGHT,
        })
        st.markdown(
            "The objective combines priority-weighted demand satisfaction with utilisation of the feasible "
            "water target. Allocations cannot exceed individual recommendations or the available water budget."
        )

    st.divider()
    st.subheader("Optimisation Results")
    run = hybrid_run(st.session_state.get("simulation_results"))
    rows = ga_daily_rows(run)
    if not rows:
        st.info("Run Hybrid AI or Compare both strategies in Simulation Setup to display stored GA telemetry.")
        return

    s = run["summary"]
    st.caption(f"{s['scenario_name']} · {s['completed_days']} days · saved optimisation results")
    df = pd.DataFrame(rows)
    a, b, c = st.columns(3)
    a.metric("Mean Daily Best Fitness", f"{df['Best fitness'].mean():.4f}")
    b.metric("Mean Satisfaction", f"{df['Satisfaction score'].mean():.2%}")
    c.metric("Mean Target Utilisation", f"{df['Utilisation score'].mean():.2%}")
    a, b, c = st.columns(3)
    a.metric("Total Applied Allocation", f"{df['Applied allocation (L)'].sum():,.2f} L")
    b.metric("Total Optimisation Time", f"{df['Execution time (s)'].sum():.3f} s")
    c.metric("Days Meeting Constraints", f"{int(df['Constraints satisfied'].sum())}/{len(df)}")
    if not df["Constraints satisfied"].all():
        st.warning("At least one stored optimisation result did not satisfy its constraints.")
    st.caption("Target utilisation is relative to the smaller of available water and the total fuzzy recommendation, not necessarily the entire reservoir.")

    st.subheader("Daily Optimisation Quality")
    st.line_chart(df.set_index("Day")[["Best fitness", "Satisfaction score", "Utilisation score"]],
                  x_label="Day", y_label="Objective score")

    st.subheader("Daily Fitness Convergence")
    day = st.selectbox("Simulation day", sorted(df["Day"].unique()), key="ga_result_day")
    selected = df[df["Day"] == day].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Best Fitness", f"{selected['Best fitness']:.4f}")
    b.metric("Generations Run", int(selected["Generations"]))
    c.metric("Convergence Generation", int(selected["Convergence generation"]))
    history = pd.DataFrame(ga_convergence_rows(run, day))
    if len(history) > 1:
        st.line_chart(history.set_index("History index")[["Best fitness", "Mean fitness"]],
                      x_label="History index (0 = initial population)", y_label="Fitness")
    elif len(history) == 1:
        st.info("Only one fitness record is available for this day (e.g. an analytical shortcut for zero water or one crop); there is no iterative convergence curve.")
        st.dataframe(history, hide_index=True)
    else:
        st.info("No convergence history was recorded for this day.")

    st.subheader("Water Allocation Across Crop Plots")
    plots = pd.DataFrame(ga_plot_rows(run, day))
    st.bar_chart(plots.set_index("Plot ID")[["Recommended water (L)", "Allocated water (L)"]],
                 stack=False, y_label="Water volume (L)")
    st.dataframe(plots.round(4), hide_index=True, use_container_width=True)
    st.subheader("Daily Telemetry")
    st.dataframe(df.round(4), hide_index=True, use_container_width=True)

    a, b, c = st.columns(3)
    a.download_button("Download GA Telemetry (CSV)", df.to_csv(index=False).encode("utf-8"),
                      "ga_daily_telemetry.csv", "text/csv")
    b.download_button("Download Convergence (CSV)",
                      pd.DataFrame(ga_convergence_rows(run)).to_csv(index=False).encode("utf-8"),
                      "ga_convergence.csv", "text/csv")
    c.download_button("Download Allocation (CSV)",
                      pd.DataFrame(ga_plot_rows(run)).to_csv(index=False).encode("utf-8"),
                      "ga_plot_allocations.csv", "text/csv")
