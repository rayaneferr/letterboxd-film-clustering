"""Client TMDB : enrichit les films Letterboxd avec des métadonnées.

Stratégie : on cherche chaque film par (titre, année) sur TMDB, puis on
récupère ses détails (genres, synopsis, mots-clés, casting, durée...).
Un cache JSON local évite de re-taper l'API à chaque exécution.
"""

import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("TMDB_API_KEY")
BASE_URL = "https://api.themoviedb.org/3"
CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "tmdb_cache.json"


def _load_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text())
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2))


def _get(endpoint: str, **params) -> dict:
    """Appel GET authentifié vers l'API TMDB."""
    if not API_KEY:
        raise RuntimeError("TMDB_API_KEY manquante : copie .env.example en .env et renseigne ta clé.")
    params["api_key"] = API_KEY
    resp = requests.get(f"{BASE_URL}{endpoint}", params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def search_movie(title: str, year: int | None = None) -> dict | None:
    """Renvoie le premier résultat TMDB pour un (titre, année), ou None."""
    params = {"query": title}
    if year:
        params["year"] = int(year)
    results = _get("/search/movie", **params).get("results", [])
    return results[0] if results else None


def movie_details(movie_id: int) -> dict:
    """Détails complets d'un film (genres, mots-clés, casting via append)."""
    return _get(f"/movie/{movie_id}", append_to_response="keywords,credits")


def enrich(films, sleep: float = 0.05):
    """Enrichit un DataFrame Letterboxd (colonnes name/year) via TMDB.

    Utilise le cache ; ne requête que les films encore inconnus.
    Renvoie le DataFrame augmenté (tmdb_id, overview, genres, keywords, ...).
    """
    import pandas as pd  # import local pour garder le module léger

    cache = _load_cache()
    rows = []
    for _, film in films.iterrows():
        key = film["uri"]
        if key not in cache:
            hit = search_movie(film["name"], film.get("year"))
            cache[key] = movie_details(hit["id"]) if hit else {}
            time.sleep(sleep)  # on reste poli avec l'API
        d = cache[key]
        rows.append(
            {
                "uri": key,
                "tmdb_id": d.get("id"),
                "overview": d.get("overview", ""),
                "genres": [g["name"] for g in d.get("genres", [])],
                "keywords": [k["name"] for k in d.get("keywords", {}).get("keywords", [])],
                "runtime": d.get("runtime"),
                "tmdb_rating": d.get("vote_average"),
                "poster_path": d.get("poster_path"),
            }
        )
    _save_cache(cache)
    return films.merge(pd.DataFrame(rows), on="uri", how="left")


if __name__ == "__main__":
    hit = search_movie("Parasite", 2019)
    print(hit["title"], hit["id"] if hit else "introuvable")
