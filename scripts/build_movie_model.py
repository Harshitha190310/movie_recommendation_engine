"""Build the content-based movie recommender from the TMDB 5000 dataset.

Reads:  data/raw/tmdb_5000_movies.csv, data/raw/tmdb_5000_credits.csv
Writes: models/movies.csv            (display metadata, one row per movie)
        models/movie_neighbors.npz   (top-K most similar movies + scores)

Each movie becomes a "tag" document built from its overview, genres,
keywords, top cast and director. Documents are vectorised with a bag of
words model and compared with cosine similarity.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "models"
TOP_K = 20
TOP_CAST = 3


def names(cell: str, limit: int | None = None) -> list[str]:
    """Extract the "name" fields from a JSON-like list column."""
    items = ast.literal_eval(cell) if isinstance(cell, str) else []
    out = [item["name"] for item in items]
    return out[:limit] if limit else out


def director(cell: str) -> list[str]:
    crew = ast.literal_eval(cell) if isinstance(cell, str) else []
    return [p["name"] for p in crew if p.get("job") == "Director"][:1]


def squash(tokens: list[str]) -> list[str]:
    """Make multi-word names a single token: "Sam Worthington" -> "samworthington"."""
    return [t.replace(" ", "").lower() for t in tokens]


def main() -> None:
    movies = pd.read_csv(RAW / "tmdb_5000_movies.csv")
    credits = pd.read_csv(RAW / "tmdb_5000_credits.csv")
    df = movies.merge(credits[["movie_id", "cast", "crew"]], left_on="id", right_on="movie_id")
    df = df.dropna(subset=["overview"]).reset_index(drop=True)

    df["genre_list"] = df["genres"].apply(names)
    df["cast_list"] = df["cast"].apply(lambda c: names(c, TOP_CAST))
    df["director_list"] = df["crew"].apply(director)
    keywords = df["keywords"].apply(names)

    df["tags"] = (
        df["overview"].str.lower()
        + " " + df["genre_list"].apply(squash).str.join(" ")
        + " " + keywords.apply(squash).str.join(" ")
        + " " + df["cast_list"].apply(squash).str.join(" ")
        + " " + df["director_list"].apply(squash).str.join(" ")
    )

    vectors = CountVectorizer(max_features=5000, stop_words="english").fit_transform(df["tags"])
    sim = cosine_similarity(vectors).astype(np.float32)
    np.fill_diagonal(sim, -1.0)  # never recommend the movie itself

    idx = np.argsort(-sim, axis=1)[:, :TOP_K]
    scores = np.take_along_axis(sim, idx, axis=1)

    meta = pd.DataFrame(
        {
            "tmdb_id": df["id"],
            "title": df["title"],
            "year": pd.to_datetime(df["release_date"], errors="coerce").dt.year.astype("Int64"),
            "genres": df["genre_list"].str.join(", "),
            "runtime": df["runtime"].round().astype("Int64"),
            "rating": df["vote_average"],
            "votes": df["vote_count"],
            "director": df["director_list"].str.join(", "),
            "cast": df["cast_list"].str.join(", "),
            "overview": df["overview"],
        }
    )

    # Some titles repeat (e.g. "Batman" 1966 and 1989), so the picker uses "Title (Year)".
    meta.insert(
        1, "label", meta["title"] + meta["year"].map(lambda y: f" ({y})" if pd.notna(y) else "")
    )
    if meta["label"].duplicated().any():
        raise ValueError("Movie labels are not unique")

    OUT.mkdir(exist_ok=True)
    meta.to_csv(OUT / "movies.csv", index=False)
    np.savez_compressed(OUT / "movie_neighbors.npz", idx=idx.astype(np.int32), scores=scores)
    print(f"Saved {len(meta)} movies, top {TOP_K} neighbours each -> {OUT}")


if __name__ == "__main__":
    main()
