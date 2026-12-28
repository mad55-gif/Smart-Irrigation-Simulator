
import streamlit as st


def render_about():

    st.title("About Project")
    st.caption("Smart Irrigation and Crop Water Management System")
    st.divider()

    # ==========================================
    # PROJECT INTRODUCTION
    # ==========================================

    st.subheader("Project Overview")

    st.markdown("""
    The **Smart Irrigation Simulator** is a computational intelligence
    project focused on improving irrigation water management through
    intelligent techniques.

    The system simulates crop water requirements and water allocation
    under different farming conditions. It is designed to support
    efficient water usage and better irrigation decision-making.
    """)

    st.divider()

    # ==========================================
    # PROJECT OBJECTIVES
    # ==========================================

    st.subheader("Project Objectives")

    st.markdown("""
    - Simulate crop water requirements under different environmental
      conditions.
    - Analyse soil moisture and rainfall information.
    - Manage available water resources across crop zones.
    - Explore computational intelligence techniques for irrigation
      decision-making and optimisation.
    - Evaluate irrigation performance using simulation results.
    """)

    st.divider()

    # ==========================================
    # SYSTEM MODULES
    # ==========================================

    st.subheader("System Modules")

    modules = [
        (
            "Overview Dashboard",
            "Displays simulation summaries, water usage, soil moisture "
            "and crop plot results."
        ),
        (
            "Simulation Setup",
            "Allows users to configure farming scenarios and run "
            "multi-day irrigation simulations."
        ),
        (
            "Neural Network",
            "Reserved for crop water requirement prediction."
        ),
        (
            "Fuzzy Logic",
            "Reserved for fuzzy-based irrigation decision-making."
        ),
        (
            "Genetic Algorithm",
            "Reserved for optimisation of irrigation water allocation."
        ),
        (
            "Performance Analysis",
            "Analyses water usage, soil moisture and simulation results."
        )
    ]

    for module_name, description in modules:
        with st.expander(module_name):
            st.write(description)

    st.divider()

    # ==========================================
    # PROJECT INFORMATION
    # ==========================================

    st.subheader("Project Information")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Course**")
        st.write("Computational Intelligence Project")

        st.markdown("**Group**")
        st.write("S3G1 Group 6")

    with col2:
        st.markdown("**Project**")
        st.write("Smart Irrigation Simulator")

        st.markdown("**Application**")
        st.write("Streamlit")

    st.divider()


    st.divider()

    # ==========================================
    # TEAM CONTRIBUTIONS
    # ==========================================

    st.subheader("Team Contributions")

    st.caption("S3G1 Group 6")

    team_members = [
        {
            "name": "Alif Farhan",
            "role": "Neural Network Development"
        },
        {
            "name": "Amirrasyid",
            "role": "Fuzzy Logic Development"
        },
        {
            "name": "Azim",
            "role": "Genetic Algorithm Development"
        },
        {
            "name": "Zulaikha",
            "role": "Dashboard Development & Integration"
        },
        {
            "name": "Syed",
            "role": "Hybrid AI"
        }
    ]

    columns = st.columns(2)

    for index, member in enumerate(team_members):
        with columns[index % 2]:
            with st.container(border=True):
                st.markdown(f"**{member['name']}**")
                st.caption(member["role"])

    st.caption(
        "Smart Irrigation Simulator | S3G1 Group 6"
    )
