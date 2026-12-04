"""Download the raw datasets into data/raw/.

The originals are on Kaggle (login required):
  - TMDB 5000 Movie Dataset: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
  - Anime Recommendations Database: https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database
This script fetches public copies of the same files from Hugging Face so no login is needed.
If you already downloaded them from Kaggle, just put the CSVs in data/raw/ instead.
"""

from pathlib import Path

import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = {
    "tmdb_5000_movies.csv": "https://huggingface.co/datasets/jyshbgde/cinescopeDataset/resolve/main/tmdb_5000_movies.csv",
    "tmdb_5000_credits.csv": "https://huggingface.co/spaces/avngrstark/Movie-Recommendation-System/resolve/main/data/tmdb_5000_credits.csv",
    "anime.csv": "https://huggingface.co/spaces/Rianknow/anime-rec/resolve/main/anime.csv",
    "rating.csv": "https://huggingface.co/spaces/Rianknow/anime-rec/resolve/main/rating.csv",
}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = RAW / name
        if target.exists():
            print(f"skip  {name} (already present)")
            continue
        print(f"fetch {name} ...", flush=True)
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            tmp = target.with_suffix(".part")
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
            tmp.replace(target)
    print(f"Done. Files are in {RAW}")


if __name__ == "__main__":
    main()
