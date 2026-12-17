"""Build web/reelhouse/data.json from the trained MovieLens bundle.

data.json is not committed: it contains MovieLens ratings, which GroupLens does not
allow to be redistributed. Rebuild it locally after running the MovieLens benchmark
(see ArchitectureDocumentation/benchmarking/README.md):

    python web/reelhouse/build_data.py \
        ArchitectureDocumentation/model-parameters/movielens.yaml \
        <path>/ml-latest-small/movies.csv \
        web/reelhouse/data.json

Then serve the folder, for example:
    python -m http.server 8080 --directory web/reelhouse
"""
import json
import logging
import random
import re
import sys
from pathlib import Path

import pandas as pd

from movie_recommender.config import load_config
from movie_recommender.pipeline import recommendation_service

logging.disable(logging.CRITICAL)

PROFILES = 150      # most active training users shown as viewers
RECS = 24           # recommendations per viewer
SIMILAR = 12        # "more like this" per movie
HISTORY = 80        # latest rated movies kept per viewer
FIRST = ["Maya", "Liam", "Aisha", "Noah", "Priya", "Ethan", "Sofia", "Arjun", "Chloe", "Mateo", "Hana", "Lucas", "Zara", "Kenji",
         "Amara", "Leo", "Isla", "Ravi", "Nora", "Diego", "Elena", "Omar", "Freya", "Kai", "Leila", "Theo", "Mira", "Jonah", "Ana",
         "Felix", "Yuki", "Samir", "Ivy", "Marcus", "Nia", "Oscar", "Tara", "Hugo", "Lena", "Rohan", "Clara", "Malik", "Ingrid",
         "Tomas", "Esme", "Kofi", "Ruby", "Andre", "Sana", "Milo"]
ARTICLES = r"The|A|An|L'|La|Le|Les|Il|Das|Der|Die"


def split_title(raw: str) -> tuple[str, int | None]:
    """'Matrix, The (1999)' -> ('The Matrix', 1999)."""
    match = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", raw)
    title, year = (match.group(1), int(match.group(2))) if match else (raw, None)
    moved = re.match(rf"^(.*?), ({ARTICLES})( \(.*\))?$", title)
    if moved:
        title = f"{moved.group(2)} {moved.group(1)}{moved.group(3) or ''}".replace("L' ", "L'")
    return title, year


def made_up_names(count: int) -> list[str]:
    """Deterministic fictional display names; they do not identify real raters."""
    pairs = [f"{first} {last}." for first in FIRST for last in "ABCDEFGHJKLMNPRSTVW"]
    random.Random(7).shuffle(pairs)
    return pairs[:count]


def main(config_path: str, movies_csv: str, out_path: str) -> None:
    config = load_config(config_path)
    service = recommendation_service(config)
    train = pd.read_csv(Path(config.data.processed_dir) / "train.csv")

    info = {int(r.movieId): (*split_title(r.title), r.genres.split("|")) for r in pd.read_csv(movies_csv).itertuples()}
    stats = train.groupby("item_id").rating.agg(["count", "mean"])
    movies = {int(i): [*info[int(i)], int(r["count"]), round(float(r["mean"]), 2)] for i, r in stats.iterrows()}

    train["day"] = pd.to_datetime(train.timestamp, utc=True).dt.strftime("%Y-%m-%d")
    newest_first = train.sort_values("timestamp", ascending=False)
    active = [int(u) for u in train.user_id.value_counts().index[:PROFILES]]

    def recs(user):
        return [[int(r["item_id"]), round(float(r["score"]), 3)] for r in service.recommend(user, RECS)]

    profiles = []
    for name, uid in zip(made_up_names(len(active)), active):
        rated = train[train.user_id == uid]
        loved = rated.sort_values(["rating", "timestamp"], ascending=[False, False]).item_id.head(6)
        history = newest_first[newest_first.user_id == uid].head(HISTORY)
        profiles.append({
            "name": name, "uid": uid, "recs": recs(uid), "strategy": service.recommend(uid, 1)[0]["strategy"],
            "loved": [int(i) for i in loved], "rated": int(len(rated)),
            "hist": [[int(r.item_id), float(r.rating), r.day] for r in history.itertuples() if int(r.item_id) in movies],
        })
    profiles.append({"name": "New viewer", "uid": None, "recs": recs("new-viewer"),
                     "strategy": service.recommend("new-viewer", 1)[0]["strategy"], "loved": [], "rated": 0, "hist": []})

    similar = {mid: [[int(r["item_id"]), round(float(r["score"]), 3)] for r in service.similar_movies(mid, SIMILAR)] for mid in movies}
    Path(out_path).write_text(json.dumps({"movies": movies, "profiles": profiles, "similar": similar}, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(movies)} movies and {len(profiles)} viewers to {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
