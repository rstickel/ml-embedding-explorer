import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap.umap_ as umap
import streamlit as st

@st.cache_resource(ttl=3600) # Cache the DR model instances for an hour
def get_pca_model(n_components: int):
    return PCA(n_components=n_components)

@st.cache_resource(ttl=3600)
def get_tsne_model(n_components: int, perplexity: float, learning_rate: float, n_iter: int):
    return TSNE(n_components=n_components, perplexity=perplexity, learning_rate=learning_rate, n_iter=n_iter, random_state=42, n_jobs=-1)

@st.cache_resource(ttl=3600)
def get_umap_model(n_components: int, n_neighbors: int, min_dist: float):
    return umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)


def apply_pca(data: pd.DataFrame, n_components: int) -> pd.DataFrame:
    """
    Applies Principal Component Analysis (PCA) to the data.
    """
    if data.shape[1] < n_components:
        raise ValueError(f"Number of components ({n_components}) cannot be greater than number of features ({data.shape[1]}).")
    
    pca = get_pca_model(n_components)
    reduced_data = pca.fit_transform(data)
    
    return pd.DataFrame(reduced_data, columns=[f"PC{i+1}" for i in range(n_components)])


def apply_tsne(data: pd.DataFrame, n_components: int, perplexity: float, learning_rate: float, n_iter: int) -> pd.DataFrame:
    """
    Applies t-Distributed Stochastic Neighbor Embedding (t-SNE) to the data.
    Requires at least (perplexity * 3) samples.
    """
    if data.shape[0] < perplexity * 3:
        raise ValueError(
            f"t-SNE requires at least 3 * perplexity ({perplexity * 3}) samples, "
            f"but received only {data.shape[0]} samples. Consider reducing perplexity or increasing data size."
        )
    if data.shape[0] < n_components + 1: # t-SNE can sometimes fail if data points < n_components + 1
        raise ValueError(f"t-SNE requires at least {n_components + 1} samples, but received only {data.shape[0]} samples.")

    tsne = get_tsne_model(n_components, perplexity, learning_rate, n_iter)
    reduced_data = tsne.fit_transform(data)
    
    return pd.DataFrame(reduced_data, columns=[f"TSNE{i+1}" for i in range(n_components)])


def apply_umap(data: pd.DataFrame, n_components: int, n_neighbors: int, min_dist: float) -> pd.DataFrame:
    """
    Applies Uniform Manifold Approximation and Projection (UMAP) to the data.
    """
    if data.shape[0] <= n_neighbors:
        raise ValueError(
            f"UMAP requires n_samples ({data.shape[0]}) to be greater than n_neighbors ({n_neighbors}). "
            "Consider reducing n_neighbors or increasing data size."
        )

    umap_model = get_umap_model(n_components, n_neighbors, min_dist)
    reduced_data = umap_model.fit_transform(data)
    
    return pd.DataFrame(reduced_data, columns=[f"UMAP{i+1}" for i in range(n_components)])
