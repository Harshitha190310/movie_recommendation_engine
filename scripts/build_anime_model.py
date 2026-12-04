"""Build the collaborative-filtering anime recommender.

Reads:  data/raw/anime.csv, data/raw/rating.csv
Writes: models/anime.csv             (display metadata, one row per anime)
        models/anime_neighbors.npz   (top-K most similar anime + scores)

Collaborative filtering uses only user behaviour: two anime are similar
when the same users rate them in the same way. We build an anime x user
rating matrix, centre each anime's ratings on its own mean, and compare
rows with cosine similarity. On mean-centred vectors this is the Pearson
correlation between the two anime's rating patterns (unrated = 0 = "average").
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "models"
TOP_K = 20
MIN_USER_RATINGS = 50     # ignore users with too little history to be informative
MIN_ANIME_RATINGS = 300   # ignore anime with too few ratings for a stable correlation


def main() -> None:
    anime = pd.read_csv(RAW / "anime.csv")
    ratings = pd.read_csv(
        RAW / "rating.csv", dtype={"user_id": np.int32, "anime_id": np.int32, "rating": np.int8}
    )

    # -1 means "watched but not rated"; it carries no preference signal.
    ratings = ratings[ratings["rating"] > 0]
    ratings = ratings[ratings["anime_id"].isin(anime["anime_id"])]

    active = ratings["user_id"].value_counts()
    ratings = ratings[ratings["user_id"].isin(active[active >= MIN_USER_RATINGS].index)]
    popular = ratings["anime_id"].value_counts()
    ratings = ratings[ratings["anime_id"].isin(popular[popular >= MIN_ANIME_RATINGS].index)]

    anime_codes, anime_ids = pd.factorize(ratings["anime_id"], sort=True)
    user_codes, user_ids = pd.factorize(ratings["user_id"])

    centred = ratings["rating"].astype(np.float32) - ratings.groupby("anime_id")["rating"].transform("mean")
    matrix = csr_matrix(
        (centred.to_numpy(np.float32), (anime_codes, user_codes)),
        shape=(len(anime_ids), len(user_ids)),
    )

    sim = cosine_similarity(matrix, dense_output=True).astype(np.float32)
    np.fill_diagonal(sim, -1.0)
    idx = np.argsort(-sim, axis=1)[:, :TOP_K]
    scores = np.take_along_axis(sim, idx, axis=1)

    meta = anime.set_index("anime_id").loc[anime_ids].reset_index()
    meta["name"] = meta["name"].map(html.unescape)
    meta["num_ratings"] = popular.loc[anime_ids].to_numpy()
    meta = meta[["anime_id", "name", "genre", "type", "episodes", "rating", "members", "num_ratings"]]

    OUT.mkdir(exist_ok=True)
    meta.to_csv(OUT / "anime.csv", index=False)
    np.savez_compressed(OUT / "anime_neighbors.npz", idx=idx.astype(np.int32), scores=scores)
    print(
        f"Used {len(ratings):,} ratings from {len(user_ids):,} users. "
        f"Saved {len(meta):,} anime, top {TOP_K} neighbours each -> {OUT}"
    )


if __name__ == "__main__":
    main()
