import pandas as pd
import pytest
from movie_recommender.data.preprocessing import chronological_split, load_canonical_csv

def test_load_interactions_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"user_id": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_canonical_csv(path, 1, 5)

def test_load_movielens_columns_and_epoch_timestamps(tmp_path):
    path = tmp_path / "ratings.csv"
    pd.DataFrame({"userId": [1, 2], "movieId": [31, 1029], "rating": [2.5, 3.0], "timestamp": [1260759144, 964982703]}).to_csv(path, index=False)
    loaded = load_canonical_csv(path, 0.5, 5.0)
    assert list(loaded.columns) == ["user_id", "item_id", "rating", "timestamp"]
    assert loaded.user_id.tolist() == [1, 2] and loaded.item_id.tolist() == [31, 1029]
    assert loaded.timestamp.tolist() == pd.to_datetime(["2009-12-14 02:52:24", "2000-07-30 18:45:03"], utc=True).tolist()

def test_load_canonical_columns_with_iso_timestamps(tmp_path):
    path = tmp_path / "canonical.csv"
    pd.DataFrame({"user_id": ["u1"], "item_id": ["m1"], "rating": [4], "timestamp": ["2024-01-02T03:04:05Z"]}).to_csv(path, index=False)
    loaded = load_canonical_csv(path, 1, 5)
    assert loaded.timestamp.iloc[0] == pd.Timestamp("2024-01-02T03:04:05Z")

def test_chronological_split_preserves_time_order():
    frame = pd.DataFrame({"user_id": [1,1,2,2], "item_id": [1,2,1,2], "rating": [3,4,2,5], "timestamp": pd.to_datetime(["2024-01-04","2024-01-01","2024-01-03","2024-01-02"], utc=True)})
    train, validation, test = chronological_split(frame, 0.25, 0.25)
    assert train.timestamp.max() <= validation.timestamp.min() <= test.timestamp.min()
    assert (len(train), len(validation), len(test)) == (2, 1, 1)
