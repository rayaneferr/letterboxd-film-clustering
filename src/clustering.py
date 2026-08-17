"""Réduction de dimension, clustering et interprétation."""

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score


def reduce_2d(features: np.ndarray, random_state: int = 42) -> np.ndarray:
    """Projette en 2D pour la visualisation (UMAP)."""
    import umap

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=random_state)
    return reducer.fit_transform(features)


def cluster(features: np.ndarray, min_cluster_size: int = 8) -> np.ndarray:
    """Clustering par densité (HDBSCAN) : trouve le nombre de clusters seul.

    Les points d'étiquette -1 sont les films « inclassables » (bruit).
    """
    import hdbscan

    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    return clusterer.fit_predict(features)


def silhouette(features: np.ndarray, labels: np.ndarray) -> float:
    """Score de silhouette (qualité de séparation), bruit exclu."""
    mask = labels != -1
    if len(set(labels[mask])) < 2:
        return float("nan")
    return silhouette_score(features[mask], labels[mask])


def describe_clusters(films: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Résumé lisible par cluster : taille, genres dominants, note moyenne."""
    df = films.copy()
    df["cluster"] = labels
    summary = []
    for c, grp in df[df["cluster"] != -1].groupby("cluster"):
        top_genres = pd.Series([g for gs in grp["genres"] for g in (gs or [])])
        summary.append(
            {
                "cluster": c,
                "size": len(grp),
                "top_genres": ", ".join(top_genres.value_counts().head(3).index),
                "avg_rating": pd.to_numeric(grp["rating"], errors="coerce").mean(),
                "examples": ", ".join(grp["name"].head(3)),
            }
        )
    return pd.DataFrame(summary)
