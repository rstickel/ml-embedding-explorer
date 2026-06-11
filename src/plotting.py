import pandas as pd
import plotly.express as px

def plot_embeddings(reduced_data: pd.DataFrame, labels: pd.Series = None, dimensions: str = "2D", title: str = "Embedding Plot"):
    """
    Generates an interactive Plotly scatter plot for reduced embeddings.
    """
    
    # Determine column names based on available components
    x_col = reduced_data.columns[0]
    y_col = reduced_data.columns[1]
    z_col = reduced_data.columns[2] if dimensions == "3D" and len(reduced_data.columns) > 2 else None

    if dimensions == "2D":
        fig = px.scatter(
            reduced_data,
            x=x_col,
            y=y_col,
            color=labels.astype(str) if labels is not None else None, # Convert labels to string for discrete colors
            title=title,
            hover_data=[labels.name] if labels is not None else None
        )
        fig.update_layout(xaxis_title=x_col, yaxis_title=y_col)
    elif dimensions == "3D" and z_col is not None:
        fig = px.scatter_3d(
            reduced_data,
            x=x_col,
            y=y_col,
            z=z_col,
            color=labels.astype(str) if labels is not None else None, # Convert labels to string for discrete colors
            title=title,
            hover_data=[labels.name] if labels is not None else None
        )
        fig.update_layout(scene=dict(xaxis_title=x_col, yaxis_title=y_col, zaxis_title=z_col))
    else:
        # Fallback to 2D if 3D is requested but only 2 components are available
        fig = px.scatter(
            reduced_data,
            x=x_col,
            y=y_col,
            color=labels.astype(str) if labels is not None else None, 
            title=f"{title} (2D Fallback)",
            hover_data=[labels.name] if labels is not None else None
        )
        fig.update_layout(xaxis_title=x_col, yaxis_title=y_col)
        # It might be good to raise a warning in the main app.py, but here we just render 2D.

    fig.update_traces(marker=dict(size=5, opacity=0.8))
    fig.update_layout(height=600, legend_title_text="Labels" if labels is not None else "")

    return fig
