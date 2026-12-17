"""Convert MovieLens ratings.csv into the project's canonical CSV format.

Keeps only movies with at least MIN_RATINGS ratings and writes
user_id, item_id, rating, timestamp (ISO 8601, UTC).

Usage:
    python ArchitectureDocumentation/benchmarking/convert_movielens.py \
        path/to/ml-latest-small/ratings.csv data/raw/movielens_small.csv
"""
import sys

import pandas as pd

MIN_RATINGS = 25


def main(source: str, target: str) -> None:
    ratings = pd.read_csv(source)
    counts = ratings.movieId.value_counts()
    ratings = ratings[ratings.movieId.isin(counts[counts >= MIN_RATINGS].index)]
    out = pd.DataFrame({
        "user_id": ratings.userId,
        "item_id": ratings.movieId,
        "rating": ratings.rating,
        "timestamp": pd.to_datetime(ratings.timestamp, unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    out.to_csv(target, index=False)
    print(f"{len(out)} ratings, {out.user_id.nunique()} users, {out.item_id.nunique()} movies -> {target}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
