"""Load the prebuilt models and answer "what's similar to X?" queries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = Path(__file__).resolve().parents[1] / "models"


@dataclass(frozen=True)
class Recommender:
    """Item-to-item recommender backed by a precomputed neighbour table."""

    items: pd.DataFrame
    neighbors: np.ndarray  # (n_items, K) row indices into `items`
    scores: np.ndarray     # (n_items, K) similarity of each neighbour
    title_col: str

    @property
    def titles(self) -> list[str]:
        return self.items[self.title_col].tolist()

    @property
    def max_k(self) -> int:
        return self.neighbors.shape[1]

    def index_of(self, title: str) -> int:
        matches = np.flatnonzero(self.items[self.title_col].to_numpy() == title)
        if matches.size == 0:
            raise KeyError(f"Unknown title: {title!r}")
        return int(matches[0])

    def recommend(self, title: str, k: int = 10) -> pd.DataFrame:
        """Return the k items most similar to `title`, best first, with a `similarity` column."""
        if not 1 <= k <= self.max_k:
            raise ValueError(f"k must be between 1 and {self.max_k}")
        row = self.index_of(title)
        result = self.items.iloc[self.neighbors[row, :k]].copy()
        result["similarity"] = self.scores[row, :k]
        return result.reset_index(drop=True)


def _load(meta_file: str, neighbor_file: str, title_col: str) -> Recommender:
    items = pd.read_csv(MODELS / meta_file)
    with np.load(MODELS / neighbor_file) as data:
        neighbors, scores = data["idx"], data["scores"]
    if len(items) != len(neighbors):
        raise ValueError(f"{meta_file} and {neighbor_file} are out of sync; rebuild the models")
    return Recommender(items, neighbors, scores, title_col)


def load_movie_recommender() -> Recommender:
    return _load("movies.csv", "movie_neighbors.npz", "label")


def load_anime_recommender() -> Recommender:
    return _load("anime.csv", "anime_neighbors.npz", "name")
