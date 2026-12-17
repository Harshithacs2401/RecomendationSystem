# Benchmarking

Raw measurements and scripts behind [model-benchmark-movielens.md](../model-benchmark-movielens.md).

## Files

| File | Contents |
| --- | --- |
| [benchmark_runs.csv](benchmark_runs.csv) | One row per model and seed (4 models × 3 seeds) |
| [bench.py](bench.py) | Script that produced those measurements |
| [convert_movielens.py](convert_movielens.py) | Converts MovieLens `ratings.csv` into the project's CSV format, keeping movies with 25+ ratings |

## Columns in benchmark_runs.csv

| Column | Meaning |
| --- | --- |
| `model` | Model name in the registry |
| `seed` | Seed passed to the model (42, 7, 2024) |
| `fit_s` | Seconds to fit on the training split |
| `predict_test_s` | Seconds to predict all `test_rows` held-out ratings |
| `test_rows` | Ratings in the test split (6,252) |
| `recommend_ms_per_user` | Mean milliseconds for one top-10 list, over the 50 most active training users; seed 42 only |
| `size_mb` | Size of the pickled fitted model |
| `val_rmse`, `test_rmse` | RMSE on validation and test for that seed |

## Environment

Windows 11 laptop, Intel Core 11th gen CPU, 8 logical cores, no GPU. Python 3.12.7, PyTorch 2.16.0 CPU build, 8 PyTorch threads. Timings vary by 10–30% between runs on a busy machine.

## Re-run

MovieLens data is not stored in the repository: its licence does not allow redistribution. Download [ml-latest-small](https://grouplens.org/datasets/movielens/) first.

```bash
python ArchitectureDocumentation/benchmarking/convert_movielens.py <path>/ml-latest-small/ratings.csv data/raw/movielens_small.csv
python -m movie_recommender preprocess --config ArchitectureDocumentation/model-parameters/movielens.yaml
python -m movie_recommender train      --config ArchitectureDocumentation/model-parameters/movielens.yaml
python -m movie_recommender evaluate   --config ArchitectureDocumentation/model-parameters/movielens.yaml --split validation
python -m movie_recommender evaluate   --config ArchitectureDocumentation/model-parameters/movielens.yaml --split test
python ArchitectureDocumentation/benchmarking/bench.py ArchitectureDocumentation/model-parameters/movielens.yaml benchmark_runs.json
```

`evaluate` writes its comparison CSVs to `models/evaluations/movielens/`; copy them into [../validation/](../validation/) to update the stored results. The whole run takes about 3 minutes.
