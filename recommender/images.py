"""Fetch poster / cover image URLs. Every function returns None on any failure,
so a missing key or a network problem never breaks the recommendations."""

from __future__ import annotations

import time

import requests

TIMEOUT = 4
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w342"
JIKAN_MIN_INTERVAL = 0.4  # Jikan allows ~3 requests/second
JIKAN_BACKOFF = 300       # after a network failure, stop calling Jikan for 5 minutes
_last_jikan_call = 0.0
_jikan_down_until = 0.0


def tmdb_poster_url(tmdb_id: int, api_key: str | None) -> str | None:
    if not api_key:
        return None
    try:
        resp = requests.get(
            f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}",
            params={"api_key": api_key},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        path = resp.json().get("poster_path")
    except (requests.RequestException, ValueError):
        return None
    return f"{TMDB_IMAGE_BASE}{path}" if path else None


def jikan_cover_url(mal_id: int) -> str | None:
    """Cover art for a MyAnimeList id via the public Jikan API (no key needed)."""
    global _last_jikan_call, _jikan_down_until
    if time.monotonic() < _jikan_down_until:
        return None  # service recently unreachable; don't make every card wait for a timeout
    wait = JIKAN_MIN_INTERVAL - (time.monotonic() - _last_jikan_call)
    if wait > 0:
        time.sleep(wait)
    _last_jikan_call = time.monotonic()
    try:
        resp = requests.get(f"https://api.jikan.moe/v4/anime/{int(mal_id)}", timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.json()["data"]["images"]["jpg"]["image_url"]
    except (requests.ConnectionError, requests.Timeout):
        _jikan_down_until = time.monotonic() + JIKAN_BACKOFF
        return None
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None
