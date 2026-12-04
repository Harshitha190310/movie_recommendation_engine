"""MoviEngine: a Streamlit app with two recommenders.

- Hollywood movies: content-based (cosine similarity over plot, genres,
  keywords, cast and director from the TMDB 5000 dataset).
- Anime: collaborative filtering (Pearson correlation of user ratings).

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html
import os

import pandas as pd
import streamlit as st

from recommender.engine import Recommender, load_anime_recommender, load_movie_recommender
from recommender.images import jikan_cover_url, tmdb_poster_url

st.set_page_config(page_title="MoviEngine", page_icon="🎬", layout="wide")

CARDS_PER_ROW = 5


@st.cache_resource
def movies() -> Recommender:
    return load_movie_recommender()


@st.cache_resource
def anime() -> Recommender:
    return load_anime_recommender()


def tmdb_api_key() -> str | None:
    key = os.environ.get("TMDB_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("TMDB_API_KEY")
    except Exception:  # no secrets.toml at all
        return None


class ImageMissing(Exception):
    """Raised inside cached functions so that failed lookups are not cached."""


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def _cached_poster(tmdb_id: int, api_key: str) -> str:
    url = tmdb_poster_url(tmdb_id, api_key)
    if url is None:
        raise ImageMissing
    return url


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def _cached_cover(mal_id: int) -> str:
    url = jikan_cover_url(mal_id)
    if url is None:
        raise ImageMissing
    return url


def movie_poster(tmdb_id: int, api_key: str) -> str | None:
    try:
        return _cached_poster(tmdb_id, api_key)
    except ImageMissing:
        return None


def anime_cover(mal_id: int) -> str | None:
    try:
        return _cached_cover(mal_id)
    except ImageMissing:
        return None


def placeholder(title: str) -> None:
    st.markdown(
        f"""<div style="aspect-ratio:2/3;border-radius:8px;display:flex;align-items:center;
        justify-content:center;text-align:center;padding:12px;font-weight:600;
        background:linear-gradient(160deg,#2b2d42,#8d99ae);color:#fff;">
        {html.escape(title)}</div>""",
        unsafe_allow_html=True,
    )


def show_cards(rows: pd.DataFrame, render) -> None:
    for start in range(0, len(rows), CARDS_PER_ROW):
        cols = st.columns(CARDS_PER_ROW)
        for col, (_, row) in zip(cols, rows.iloc[start : start + CARDS_PER_ROW].iterrows()):
            with col:
                render(row)


def fmt(value, suffix: str = "") -> str:
    return "?" if pd.isna(value) else f"{value}{suffix}"


# ---------------------------------------------------------------- movies tab
def movie_tab() -> None:
    rec = movies()
    api_key = tmdb_api_key()
    st.subheader("Content-based Hollywood movie recommender")
    st.caption(
        "Finds movies with a similar plot, genres, keywords, lead cast and director "
        "(cosine similarity over TMDB 5000 metadata)."
    )
    if not api_key:
        st.info("Posters are off: set a `TMDB_API_KEY` to show them (see README).", icon="🖼️")

    left, right = st.columns([3, 1])
    default = rec.titles.index("The Dark Knight (2008)")
    choice = left.selectbox("Pick a movie you like", rec.titles, index=default, key="movie_pick")
    k = right.slider("How many?", 5, rec.max_k, 10, step=5, key="movie_k")

    picked = rec.items.iloc[rec.index_of(choice)]
    with st.expander(f"About {choice}", expanded=False):
        st.write(picked["overview"])
        st.caption(f"Director: {fmt(picked['director'])} · Cast: {fmt(picked['cast'])}")

    def render(row) -> None:
        url = movie_poster(int(row["tmdb_id"]), api_key) if api_key else None
        if url:
            st.image(url, width="stretch")
        else:
            placeholder(row["title"])
        st.markdown(f"**{row['title']}**")
        st.caption(
            f"{fmt(row['year'])} · {fmt(row['runtime'], ' min')} · ⭐ {row['rating']:.1f}\n\n"
            f"{fmt(row['genres'])}\n\nMatch: {row['similarity']:.0%}"
        )

    with st.spinner("Finding similar movies..."):
        show_cards(rec.recommend(choice, k), render)


# ----------------------------------------------------------------- anime tab
def anime_tab() -> None:
    rec = anime()
    st.subheader("Collaborative-filtering anime recommender")
    st.caption(
        "Finds anime that the same viewers rated the same way "
        "(Pearson correlation over ~5.3M ratings from ~33k users)."
    )

    left, mid, right = st.columns([3, 1, 1])
    default = rec.titles.index("Death Note")
    choice = left.selectbox("Pick an anime you like", rec.titles, index=default, key="anime_pick")
    k = mid.slider("How many?", 5, rec.max_k, 10, step=5, key="anime_k")
    covers = right.toggle("Cover images", value=True, help="Fetched from MyAnimeList via Jikan")

    def render(row) -> None:
        url = anime_cover(int(row["anime_id"])) if covers else None
        if url:
            st.image(url, width="stretch")
        else:
            placeholder(row["name"])
        st.markdown(f"**{row['name']}**")
        st.caption(
            f"{fmt(row['type'])} · {fmt(row['episodes'], ' eps')} · ⭐ {fmt(row['rating'])}\n\n"
            f"{fmt(row['genre'])}\n\nMatch: {row['similarity']:.2f}"
        )

    with st.spinner("Finding similar anime..."):
        show_cards(rec.recommend(choice, k), render)


st.title("🎬 MoviEngine")
st.write("Pick something you enjoyed and get recommendations for what to watch next.")
movie, anime_ = st.tabs(["Hollywood movies", "Anime"])
with movie:
    movie_tab()
with anime_:
    anime_tab()
