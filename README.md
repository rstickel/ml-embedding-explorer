# ML Embedding Explorer

An interactive Streamlit application for visualizing high-dimensional ML embeddings. This tool allows users to upload their embedding datasets, apply various dimensionality reduction techniques (PCA, t-SNE, UMAP), and explore the reduced data through interactive 2D/3D plots.

## Features

- **Data Upload**: Supports CSV and Parquet files for embedding datasets.
- **Dimensionality Reduction**: Choose between PCA, t-SNE, and UMAP with adjustable parameters.
- **Interactive Plotting**: Visualize reduced embeddings in 2D or 3D using Plotly, with optional coloring by a label column.
- **Session State Management**: Maintains user selections and uploaded data throughout the session.

## Setup and Run

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd ML-Embedding-Explorer
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Streamlit application:**
    ```bash
    streamlit run app.py
    ```

    The application will open in your default web browser.

## Usage

1.  **Upload Data**: Use the sidebar to upload a `.csv` or `.parquet` file containing your embeddings.
2.  **Data Settings**: (Optional) Select a column from your dataset to be used as labels for coloring the plot.
3.  **Dimensionality Reduction**: Choose a DR technique (PCA, t-SNE, UMAP) and adjust its specific parameters.
4.  **Plot Settings**: Select whether you want a 2D or 3D visualization.
5.  **Generate Plot**: Click the "Apply DR and Plot Embeddings" button to process your data and display the interactive plot.

## Project Structure

```
. ML-Embedding-Explorer/
├── app.py                      # Main Streamlit application file
├── requirements.txt            # Python dependencies
├── README.md                   # Project description and setup instructions
└── src/
    ├── data_handler.py         # Functions for data loading and preprocessing
    ├── dr_techniques.py        # Implementations of PCA, t-SNE, UMAP
    ├── plotting.py             # Functions for generating Plotly visualizations
    └── utils.py                # Utility functions, e.g., session state initialization
```
