"""Parsing de l'export Letterboxd.

L'export ne contient que des colonnes minimales (Name, Year, Letterboxd URI,
et Rating pour les films notés). Ce module consolide tout ça en un seul
DataFrame « colonne vertébrale » qui sera ensuite enrichi via TMDB.
"""

from pathlib import Path

import pandas as pd

# Dossier contenant les CSV de l'export (data/raw par défaut).
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def _read_csv(name: str) -> pd.DataFrame:
    """Lit un CSV de l'export ; renvoie un DataFrame vide si absent."""
    path = RAW_DIR / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_films(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Charge les films vus + fusionne les notes quand elles existent.

    Renvoie un DataFrame avec les colonnes :
        name, year, uri, rating (NaN si le film n'est pas noté)
    """
    global RAW_DIR
    RAW_DIR = Path(raw_dir)

    watched = _read_csv("watched.csv")
    ratings = _read_csv("ratings.csv")

    watched = watched.rename(
        columns={"Name": "name", "Year": "year", "Letterboxd URI": "uri"}
    )[["name", "year", "uri"]]

    if not ratings.empty:
        ratings = ratings.rename(
            columns={"Letterboxd URI": "uri", "Rating": "rating"}
        )[["uri", "rating"]]
        watched = watched.merge(ratings, on="uri", how="left")
    else:
        watched["rating"] = pd.NA

    # On déduplique (un film peut apparaître plusieurs fois via le diary).
    watched = watched.drop_duplicates(subset="uri").reset_index(drop=True)
    return watched


if __name__ == "__main__":
    df = load_films()
    print(f"{len(df)} films chargés, {df['rating'].notna().sum()} notés.")
    print(df.head())
