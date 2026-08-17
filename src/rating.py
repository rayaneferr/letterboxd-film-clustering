"""Ouverture — prédiction exploratoire des notes des films non notés.

⚠️ Avec très peu de films notés (~21), il est impossible d'entraîner un vrai
modèle de régression sans sur-apprendre. On utilise donc une approche par
**similarité** (k plus proches voisins dans l'espace des features) : la note
prédite d'un film est la moyenne pondérée des notes de ses voisins notés.
À prendre comme une démonstration, pas comme une prédiction fiable.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor


def predict_ratings(films: pd.DataFrame, X: np.ndarray, n_neighbors: int = 5) -> pd.DataFrame:
    """Prédit une note pour les films non notés via kNN sur les features.

    - `films` : DataFrame aligné ligne à ligne avec `X` (colonne `rating`).
    - `X`     : matrice de features (embeddings + genres + numériques).
    Renvoie `films` avec une colonne `predicted_rating` (NaN pour les films
    déjà notés).
    """
    ratings = pd.to_numeric(films["rating"], errors="coerce")
    is_rated = ratings.notna().values

    # Pas assez de films notés pour trouver des voisins : on abandonne proprement.
    if is_rated.sum() < 2:
        films = films.copy()
        films["predicted_rating"] = np.nan
        return films

    k = min(n_neighbors, int(is_rated.sum()))
    # Pondération par la distance : un voisin proche pèse plus dans la moyenne.
    knn = KNeighborsRegressor(n_neighbors=k, weights="distance", metric="cosine")
    knn.fit(X[is_rated], ratings[is_rated].values)

    preds = np.full(len(films), np.nan)
    preds[~is_rated] = knn.predict(X[~is_rated])

    films = films.copy()
    films["predicted_rating"] = preds
    return films


def loo_error(films: pd.DataFrame, X: np.ndarray, n_neighbors: int = 5) -> float:
    """Erreur absolue moyenne en leave-one-out sur les films notés.

    Donne une idée (très bruitée vu le faible échantillon) de la qualité :
    on cache chaque film noté tour à tour et on tente de retrouver sa note.
    """
    ratings = pd.to_numeric(films["rating"], errors="coerce")
    idx = np.where(ratings.notna().values)[0]
    if len(idx) < 3:
        return float("nan")

    k = min(n_neighbors, len(idx) - 1)
    errors = []
    for i in idx:
        train = idx[idx != i]
        knn = KNeighborsRegressor(n_neighbors=k, weights="distance", metric="cosine")
        knn.fit(X[train], ratings.iloc[train].values)
        errors.append(abs(knn.predict(X[i : i + 1])[0] - ratings.iloc[i]))
    return float(np.mean(errors))


if __name__ == "__main__":
    from pathlib import Path

    processed = Path(__file__).resolve().parents[1] / "data" / "processed"
    films = pd.read_pickle(processed / "films_clustered.pkl")
    X = np.load(processed / "features.npy")

    films = predict_ratings(films, X)
    mae = loo_error(films, X)
    print(f"MAE leave-one-out (indicatif, échantillon minuscule) : {mae:.2f}")
    print("\nTop 10 des films non notés que je devrais adorer :")
    top = films[films["rating"].isna()].nlargest(10, "predicted_rating")
    print(top[["name", "year", "predicted_rating"]].to_string(index=False))
