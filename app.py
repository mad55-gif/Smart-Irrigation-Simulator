
import streamlit as st

from dashboard.overview import render_overview
from dashboard.simulation_setup import render_simulation_setup
from dashboard.neural_network_view import render_neural_network
from dashboard.fuzzy_logic import render_fuzzy_logic
from dashboard.genetic_algorithm import render_genetic_algorithm
from dashboard.performance_analysis import render_performance_analysis
from dashboard.about import render_about


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Irrigation Simulator",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# SESSION STATE
# ==========================================

if "simulation_config" not in st.session_state:
    st.session_state.simulation_config = None

if "simulation_results" not in st.session_state:
    st.session_state.simulation_results = None


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 10px 0 20px 0;">
            <h2 style="color:#16A34A; margin-bottom:0;">
                🌱 SMART IRRIGATION
            </h2>
            <p style="font-size:12px; color:gray;">
                Crop Water Management Simulator
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Overview Dashboard",
            "Simulation Setup",
            "Neural Network",
            "Fuzzy Logic",
            "Genetic Algorithm",
            "Performance Analysis",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.caption("S3G1 Group 6")
    st.caption("Computational Intelligence Project")


# ==========================================
# PAGE ROUTING
# ==========================================

if selected_page == "Overview Dashboard":
    render_overview()

elif selected_page == "Simulation Setup":
    render_simulation_setup()

elif selected_page == "Neural Network":
    render_neural_network()

elif selected_page == "Fuzzy Logic":
    render_fuzzy_logic()

elif selected_page == "Genetic Algorithm":
    render_genetic_algorithm()

elif selected_page == "Performance Analysis":
    render_performance_analysis()

elif selected_page == "About Project":
    render_about()
