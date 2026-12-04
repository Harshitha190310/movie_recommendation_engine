# 🎬 MoviEngine: Movie & Anime Recommendation Engine

A Streamlit web app with two recommenders:

| Tab | Technique | Data |
|---|---|---|
| **Hollywood movies** | Content-based filtering (cosine similarity) | [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata): 4,800 movies |
| **Anime** | Collaborative filtering (Pearson correlation) | [Anime Recommendations Database](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database): 5.3M ratings from 33k users on 2,700 anime |

Pick a title you enjoyed and the app shows the most similar ones, with posters, genres, ratings and a match score.

## Table of contents
- [Quick start](#quick-start)
- [Movie posters (TMDB API key)](#movie-posters-tmdb-api-key)
- [How the movie recommender works](#content-based-hollywood-movie-recommender)
- [How the anime recommender works](#collaborative-filtering-anime-recommender)
- [Rebuilding the models](#rebuilding-the-models)
- [Project structure](#project-structure)
- [Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud)

## Quick start

The trained models are already in `models/`, so the app runs without downloading any datasets.

```bash
git clone https://github.com/<your-username>/movie_recommendation_engine.git
cd movie_recommendation_engine
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Movie posters (TMDB API key)

Posters are fetched live from the [TMDB API](https://developer.themoviedb.org/docs) using each movie's TMDB id. You need a free API key:

1. Create an account at themoviedb.org and request an API key under **Settings → API**.
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key in it, or set the `TMDB_API_KEY` environment variable.

Without a key, the app still works and shows title cards in place of posters. Anime cover art comes from MyAnimeList through the free [Jikan API](https://jikan.moe/), which needs no key. You can turn covers off with the toggle in the Anime tab.

## Content-based Hollywood movie recommender

A **content-based recommender** suggests items similar to one you pick, using the items' own metadata rather than other users' behaviour.

For every movie we build a "tag" document from its **overview, genres, keywords, top 3 cast members and director**. Multi-word names are joined into one token (`Christopher Nolan` → `christophernolan`) so that a person is matched as a whole. The tags are turned into word-count vectors (5,000 most frequent words, English stop words removed), and movies are compared with **cosine similarity**:

$$\text{cos}(\theta) = \frac{A \cdot B}{\lVert A \rVert \, \lVert B \rVert}$$

Cosine similarity measures the angle between two vectors, not their length. Two movies whose descriptions point in the same "direction" score high even if one description is much longer than the other. Scores range from 0 (nothing in common) to 1 (identical tags).

Example: *The Dark Knight* → *The Dark Knight Rises*, *Batman Begins*, *Batman Returns*, ...

## Collaborative-filtering anime recommender

A **collaborative-filtering recommender** ignores what the items are about and learns from user behaviour: two anime are similar when the *same people rate them the same way*.

1. We start from the user ratings (1–10). Entries of `-1` ("watched but not rated") are dropped.
2. To keep correlations reliable, we keep only users with at least 50 ratings and anime with at least 300 ratings.
3. We build an **anime × user** rating matrix and subtract each anime's mean rating from its row.
4. Cosine similarity between these mean-centred rows is the **Pearson correlation** between two anime's rating patterns. A user who didn't rate an anime counts as "average" (0 after centring).

$$r_{AB} = \frac{\sum_u (r_{A,u} - \bar r_A)(r_{B,u} - \bar r_B)}{\sqrt{\sum_u (r_{A,u} - \bar r_A)^2}\,\sqrt{\sum_u (r_{B,u} - \bar r_B)^2}}$$

Pearson correlation looks at whether ratings rise and fall *together*. It is not thrown off by one show being rated higher overall than another. The match score runs from −1 to 1, and higher means viewers who liked one liked the other.

Example: *Death Note* → *Code Geass*, *Code Geass R2*, *Shingeki no Kyojin*, ...

## Rebuilding the models

The app reads small precomputed files in `models/`: item metadata and the top 20 neighbours for every item. Storing only the neighbours keeps the repo at about 3 MB; the full 4,800 × 4,800 movie similarity matrix would be about 90 MB. To rebuild them from the raw data:

```bash
pip install -r requirements-dev.txt
python scripts/download_data.py        # ~160 MB into data/raw/ (git-ignored)
python scripts/build_movie_model.py
python scripts/build_anime_model.py
pytest                                 # sanity checks + a headless run of the app
```

## Project structure

```
├── app.py                        # Streamlit UI (two tabs)
├── recommender/
│   ├── engine.py                 # loads models, recommend(title, k)
│   └── images.py                 # TMDB posters / Jikan anime covers
├── scripts/
│   ├── download_data.py          # fetch raw datasets
│   ├── build_movie_model.py      # content-based model (cosine similarity)
│   └── build_anime_model.py      # collaborative filtering (Pearson correlation)
├── models/                       # prebuilt model files used by the app
├── tests/test_recommender.py
├── requirements.txt              # runtime dependencies
└── requirements-dev.txt          # + build/test dependencies
```

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, and select this repo, the `main` branch and `app.py`.
3. Under **Advanced settings → Secrets**, add `TMDB_API_KEY = "your-key"` to enable posters.
4. Click **Deploy**.

## Credits

- Movie data and posters: [TMDB](https://www.themoviedb.org/). This product uses the TMDB API but is not endorsed or certified by TMDB.
- Anime data: [MyAnimeList](https://myanimelist.net/) via the Kaggle *Anime Recommendations Database*; cover images via [Jikan](https://jikan.moe/).

## Note: how to run it and check that it works

### Run it

First time only (sets up a virtual environment and installs everything):

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements-dev.txt
```

Every time after that:

```bash
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
streamlit run app.py
```

The app opens at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it.

> On Windows, if activating gives a "running scripts is disabled" error, run this once in PowerShell:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### Check that it works

1. **Run the tests** (with the virtual environment active):

   ```bash
   python -m pytest
   ```

   It should end with `5 passed`. The tests check both recommenders and also start the app headlessly to make sure it loads without errors.

2. **Check the app in the browser** at http://localhost:8501:
   - The page shows two tabs: **Hollywood movies** and **Anime**.
   - The Movies tab opens with *The Dark Knight (2008)* selected, and the results include *The Dark Knight Rises* and *Batman Begins*, each with a match percentage.
   - The Anime tab opens with *Death Note* selected, and the results include *Code Geass*.
   - Picking another title or moving the **How many?** slider updates the results.

3. **Images are optional.** Without a `TMDB_API_KEY` the Movies tab shows a "Posters are off" message and grey title cards; this is expected (see [Movie posters](#movie-posters-tmdb-api-key)). Anime covers need no key, but if the Jikan API is unreachable they also fall back to title cards. Recommendations work either way.
