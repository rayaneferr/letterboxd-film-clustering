# 🎬 Letterboxd Film Clustering

Clustering non supervisé de mes films Letterboxd à partir de leurs métadonnées,
avec des **embeddings de synopsis** (deep learning NLP) pour capturer le *sens*
des histoires plutôt que de simples étiquettes de genre.

> Projet portfolio liant cinéma et data science : à partir de mon historique
> Letterboxd (~291 films vus), on enrichit chaque film via l'API TMDB, on encode
> son synopsis avec un réseau de neurones, puis on fait émerger des groupes de
> films et on les interprète.

## 📊 Résultats

### 1. Une cartographie qui s'auto-organise

![Carte des clusters](assets/cluster_map.png)

Sans aucune étiquette fournie, 290 films s'organisent en **5 groupes cohérents**
(animation familiale, horreur, drame/crime, SF cérébrale, aventure/blockbuster),
uniquement à partir de la sémantique des synopsis et des genres.

### 2. Ce que ça révèle de mon goût

![Note moyenne par cluster](assets/taste_by_cluster.png)

En croisant les clusters avec mes notes, une tendance se dessine : je préfère
l'aventure/SF et le drame/crime à l'animation familiale.
*(Signal indicatif : ~21 films notés seulement.)*

### 3. Ouverture — prédire mes notes

![Films non notés recommandés](assets/top_predictions.png)

Faute d'assez de films notés pour un vrai modèle de régression, une approche
**par similarité** (k plus proches voisins dans l'espace des embeddings) suggère
les films non notés que je devrais aimer — résultats cohérents avec mes clusters
préférés.

> 🔬 **Toute la démarche, le code et les détails** sont dans le notebook :
> [`notebooks/film_clustering.ipynb`](notebooks/film_clustering.ipynb)
> (ou via [nbviewer](https://nbviewer.org/github/rayaneferr/letterboxd-film-clustering/blob/main/notebooks/film_clustering.ipynb)).

## Pipeline

1. **Ingestion** — parsing de l'export Letterboxd (`src/letterboxd.py`)
2. **Enrichissement** — métadonnées TMDB + cache local (`src/tmdb.py`)
3. **Feature engineering** — embeddings de synopsis + genres + numériques (`src/features.py`)
4. **Clustering** — UMAP + HDBSCAN + métriques (`src/clustering.py`)
5. **Analyse & viz** — notebook narratif (`notebooks/`)
6. **Ouverture** — prédiction exploratoire des notes par similarité (`src/rating.py`)

## Stack

Python · scikit-learn · sentence-transformers · UMAP · HDBSCAN · Plotly · pandas

## Installation

```bash
conda env create -f environment.yml
conda activate film-clustering

cp .env.example .env        # puis colle ta clé TMDB dans .env
```

## Données

L'export Letterboxd et le cache TMDB (`data/`) ne sont pas versionnés (données
personnelles). Récupère ton propre export via *Letterboxd → Settings → Import &
Export* et une clé API gratuite sur [themoviedb.org](https://www.themoviedb.org/).

## Statut

- [x] Ingestion Letterboxd
- [x] Enrichissement TMDB (290/291 appariés)
- [x] Embeddings + clustering (5 clusters, HDBSCAN)
- [x] Notebook d'analyse + visualisations
