"""Orchestration du pipeline : dataset enrichi -> features -> clustering.

Utilisable en script (`python src/pipeline.py`) ou importé dans le notebook.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import clustering
import features

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def run(min_cluster_size: int = 8) -> pd.DataFrame:
    """Déroule tout le pipeline et renvoie le DataFrame annoté (cluster + coords 2D)."""
    films = pd.read_pickle(PROCESSED / "films_enriched.pkl")
    # On ne garde que les films appariés avec un synopsis exploitable.
    films = films[films["tmdb_id"].notna()].reset_index(drop=True)

    X = features.build_feature_matrix(films)
    coords = clustering.reduce_2d(X)
    labels = clustering.cluster(coords, min_cluster_size=min_cluster_size)

    films["x"], films["y"] = coords[:, 0], coords[:, 1]
    films["cluster"] = labels

    films.to_pickle(PROCESSED / "films_clustered.pkl")
    np.save(PROCESSED / "features.npy", X)
    return films


if __name__ == "__main__":
    films = run()
    n_clusters = films.loc[films["cluster"] != -1, "cluster"].nunique()
    n_noise = int((films["cluster"] == -1).sum())
    print(f"{len(films)} films -> {n_clusters} clusters (+ {n_noise} inclassables)")
    print()
    print(clustering.describe_clusters(films, films["cluster"].values).to_string(index=False))
