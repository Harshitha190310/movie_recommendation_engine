import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from recommender.engine import load_anime_recommender, load_movie_recommender


@pytest.fixture(scope="module")
def movies():
    return load_movie_recommender()


@pytest.fixture(scope="module")
def anime():
    return load_anime_recommender()


def test_models_are_consistent(movies, anime):
    for rec in (movies, anime):
        assert len(rec.items) == rec.neighbors.shape[0] == rec.scores.shape[0]
        assert rec.neighbors.min() >= 0 and rec.neighbors.max() < len(rec.items)
        assert rec.items[rec.title_col].is_unique
        # neighbours are sorted best-first and never include the item itself
        assert np.all(np.diff(rec.scores, axis=1) <= 1e-6)
        assert not np.any(rec.neighbors == np.arange(len(rec.items))[:, None])


def test_movie_recommendations_are_sensible(movies):
    titles = movies.recommend("The Dark Knight (2008)", 5)["title"].tolist()
    assert "The Dark Knight Rises" in titles and "Batman Begins" in titles
    assert "Toy Story 2" in movies.recommend("Toy Story (1995)", 3)["title"].tolist()


def test_anime_recommendations_are_sensible(anime):
    names = anime.recommend("Naruto", 10)["name"].tolist()
    assert any("Naruto" in n for n in names)


def test_recommend_validates_input(movies):
    with pytest.raises(KeyError):
        movies.recommend("Definitely Not A Movie (1900)")
    with pytest.raises(ValueError):
        movies.recommend("Avatar (2009)", k=0)
    assert len(movies.recommend("Avatar (2009)", k=movies.max_k)) == movies.max_k


def test_app_renders_without_errors(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.run()
    at.toggle[0].set_value(False).run()  # skip network calls for anime covers
    assert not at.exception
    assert len(at.tabs) == 2
    at.selectbox(key="movie_pick").select("Toy Story (1995)").run()
    assert not at.exception
    assert any("Toy Story 2" in m.value for m in at.markdown)
