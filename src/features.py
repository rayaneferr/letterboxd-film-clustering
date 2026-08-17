"""Feature engineering : transforme les films enrichis en vecteurs.

Trois blocs de features sont concaténés :
  - texte    : embeddings du synopsis via un sentence-transformer (deep learning)
  - catégoriel : genres (multi-hot)
  - numérique : durée, décennie... (standardisés)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

# Modèle d'embedding multilingue léger (les synopsis TMDB peuvent être en FR/EN).
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def embed_overviews(overviews: pd.Series) -> np.ndarray:
    """Encode chaque synopsis en un vecteur sémantique dense."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = overviews.fillna("").tolist()
    return model.encode(texts, show_progress_bar=True, normalize_embeddings=True)


def build_feature_matrix(
    films: pd.DataFrame,
    text_weight: float = 1.0,
    genre_weight: float = 1.0,
    numeric_weight: float = 0.5,
) -> np.ndarray:
    """Construit la matrice de features finale (les poids ajustent l'influence)."""
    # Bloc texte
    text = embed_overviews(films["overview"]) * text_weight

    # Bloc genres (multi-hot)
    mlb = MultiLabelBinarizer()
    genres = mlb.fit_transform(films["genres"].apply(lambda g: g or [])) * genre_weight

    # Bloc numérique
    num = films[["runtime"]].copy()
    num["decade"] = (pd.to_numeric(films["year"], errors="coerce") // 10) * 10
    num = StandardScaler().fit_transform(num.fillna(num.median())) * numeric_weight

    return np.hstack([text, genres, num])
