import streamlit as st
import pandas as pd

def initialize_session_state():
    """
    Initializes default values in Streamlit's session state.
    """
    if 'data' not in st.session_state:
        st.session_state['data'] = None
    if 'file_name' not in st.session_state:
        st.session_state['file_name'] = "No Data"
    if 'features' not in st.session_state:
        st.session_state['features'] = None
    if 'labels' not in st.session_state:
        st.session_state['labels'] = None
    if 'label_column' not in st.session_state:
        st.session_state['label_column'] = None
    if 'dr_technique' not in st.session_state:
        st.session_state['dr_technique'] = "PCA"
    if 'n_components' not in st.session_state:
        st.session_state['n_components'] = 2
    if 'dr_params' not in st.session_state:
        st.session_state['dr_params'] = {}
    if 'reduced_data' not in st.session_state:
        st.session_state['reduced_data'] = None
    if 'plot_dimensions' not in st.session_state:
        st.session_state['plot_dimensions'] = "2D"
    if 'dr_applied' not in st.session_state:
        st.session_state['dr_applied'] = False
