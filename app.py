import streamlit as st
import pandas as pd
import numpy as np
from src.data_handler import load_data, get_features_labels
from src.dr_techniques import apply_pca, apply_tsne, apply_umap
from src.plotting import plot_embeddings
from src.utils import initialize_session_state

# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title="ML Embedding Explorer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Initialize Session State ---
initialize_session_state()

# --- Title and Description ---
st.title("🔬 ML Embedding Explorer")
st.markdown(
    """
    Upload your high-dimensional embedding datasets, apply various dimensionality 
    reduction techniques, and explore the results through interactive 2D/3D plots.
    """
)

# --- Sidebar for Controls ---
st.sidebar.header("Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Parquet file", type=["csv", "parquet"])

if uploaded_file is not None:
    try:
        # Load data and store in session state
        df = load_data(uploaded_file)
        st.session_state['data'] = df
        st.session_state['file_name'] = uploaded_file.name
        st.sidebar.success(f"Successfully loaded {uploaded_file.name}")
    except Exception as e:
        st.sidebar.error(f"Error loading file: {e}")
        st.session_state['data'] = None
else:
    st.session_state['data'] = None

if st.session_state['data'] is not None:
    df = st.session_state['data']
    st.sidebar.subheader("Data Settings")
    
    # Select label column
    available_columns = df.columns.tolist()
    default_label_index = 0
    if 'label' in available_columns:
        default_label_index = available_columns.index('label')
    elif 'labels' in available_columns:
        default_label_index = available_columns.index('labels')
    elif 'class' in available_columns:
        default_label_index = available_columns.index('class')

    label_column = st.sidebar.selectbox(
        "Select column for labels (optional)", 
        ['None'] + available_columns,
        index=default_label_index + 1 if default_label_index != 0 else 0
    )
    st.session_state['label_column'] = label_column if label_column != 'None' else None

    # Separate features and labels
    features, labels = get_features_labels(df, st.session_state['label_column'])
    st.session_state['features'] = features
    st.session_state['labels'] = labels

    st.sidebar.subheader("Dimensionality Reduction")
    dr_technique = st.sidebar.selectbox(
        "Select Technique",
        ("PCA", "t-SNE", "UMAP")
    )
    st.session_state['dr_technique'] = dr_technique

    n_components = st.sidebar.slider(
        "Number of Components", min_value=2, max_value=3, value=st.session_state['n_components'], key='n_components_slider'
    )
    st.session_state['n_components'] = n_components

    dr_params = {}
    if dr_technique == "PCA":
        # PCA has no primary tuning parameters beyond n_components
        pass
    elif dr_technique == "t-SNE":
        dr_params['perplexity'] = st.sidebar.slider(
            "Perplexity", min_value=5, max_value=100, value=30, step=5,
            help="The perplexity is related to the number of nearest neighbors that is used in other manifold learning algorithms."
        )
        dr_params['learning_rate'] = st.sidebar.slider(
            "Learning Rate", min_value=10.0, max_value=1000.0, value=200.0, step=10.0,
            help="The learning rate for t-SNE optimization. Typical values are between 10.0 and 1000.0."
        )
        dr_params['n_iter'] = st.sidebar.slider(
            "Number of Iterations", min_value=250, max_value=5000, value=1000, step=250,
            help="Maximum number of iterations for the optimization. Should be at least 250."
        )
    elif dr_technique == "UMAP":
        dr_params['n_neighbors'] = st.sidebar.slider(
            "Number of Neighbors", min_value=2, max_value=200, value=15, step=1,
            help="The size of local neighborhood (in terms of number of neighboring points) used for manifold approximation."
        )
        dr_params['min_dist'] = st.sidebar.slider(
            "Minimum Distance", min_value=0.0, max_value=0.99, value=0.1, step=0.01,
            help="The effective minimum distance between embedded points. Smaller values will result in a more clustered embedding."
        )
    st.session_state['dr_params'] = dr_params

    # Plotting options
    st.sidebar.subheader("Plot Settings")
    plot_dimensions = st.sidebar.radio(
        "Plot Type",
        ("2D", "3D"),
        index=0 if n_components == 2 else 1 # Default to 2D if n_components is 2
    )
    st.session_state['plot_dimensions'] = plot_dimensions

    # --- Main Content Area ---
    st.subheader("Original Data Preview")
    st.dataframe(df.head())
    st.caption(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns. Features used: {st.session_state['features'].shape[1]}")

    if st.button("Apply DR and Plot Embeddings"):
        if st.session_state['features'] is not None:
            with st.spinner(f"Applying {dr_technique}..."):
                try:
                    if dr_technique == "PCA":
                        reduced_data = apply_pca(st.session_state['features'], n_components)
                    elif dr_technique == "t-SNE":
                        reduced_data = apply_tsne(
                            st.session_state['features'], 
                            n_components, 
                            dr_params['perplexity'], 
                            dr_params['learning_rate'], 
                            dr_params['n_iter']
                        )
                    elif dr_technique == "UMAP":
                        reduced_data = apply_umap(
                            st.session_state['features'], 
                            n_components, 
                            dr_params['n_neighbors'], 
                            dr_params['min_dist']
                        )
                    
                    st.session_state['reduced_data'] = reduced_data
                    st.session_state['dr_applied'] = True
                    st.success(f"{dr_technique} applied successfully!")
                except Exception as e:
                    st.error(f"Error applying {dr_technique}: {e}")
                    st.session_state['dr_applied'] = False
        else:
            st.warning("Please upload data first.")

    if st.session_state['dr_applied'] and st.session_state['reduced_data'] is not None:
        st.subheader(f"Interactive {st.session_state['plot_dimensions']} Plot of {st.session_state['dr_technique']} Embeddings")
        
        plot_title = f"{st.session_state['dr_technique']} {st.session_state['plot_dimensions']} Plot of {st.session_state['file_name']}"

        fig = plot_embeddings(
            st.session_state['reduced_data'], 
            st.session_state['labels'], 
            st.session_state['plot_dimensions'], 
            plot_title
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        if st.session_state['data'] is not None:
            st.info("Adjust settings in the sidebar and click 'Apply DR and Plot Embeddings' to visualize.")
        else:
            st.info("Upload a CSV or Parquet file to begin.")

else:
    st.info("Upload a CSV or Parquet file to begin.")
