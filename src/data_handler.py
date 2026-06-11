import pandas as pd
import streamlit as st
import io

def load_data(uploaded_file: io.BytesIO) -> pd.DataFrame:
    """
    Loads data from an uploaded file (CSV or Parquet) into a pandas DataFrame.
    """
    file_extension = uploaded_file.name.split('.')[-1]
    
    if file_extension == 'csv':
        df = pd.read_csv(uploaded_file)
    elif file_extension == 'parquet':
        df = pd.read_parquet(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Please upload a CSV or Parquet file.")
    
    # Drop any rows with NaN values if they exist, or handle gracefully
    # For embeddings, often NaN values are not expected, or represent missing data.
    # We'll drop them for simplicity in this scaffold.
    original_rows = len(df)
    df.dropna(inplace=True)
    if len(df) < original_rows:
        st.warning(f"Dropped {original_rows - len(df)} rows containing NaN values.")

    return df

def get_features_labels(df: pd.DataFrame, label_column: str = None) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separates features (X) from an optional label column (y).
    If label_column is None, all columns are considered features, and y is None.
    """
    if label_column and label_column in df.columns:
        features = df.drop(columns=[label_column])
        labels = df[label_column]
    else:
        features = df
        labels = None # No specific label column, or column not found
    
    return features, labels
