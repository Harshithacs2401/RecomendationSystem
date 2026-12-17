# 🎬 Movie Recommendation System

A modular movie recommendation system that progresses from **statistical baselines to neural collaborative filtering**. Data processing, training, evaluation, inference, and deployment are independently testable.

> **Status:** Implemented and tested. First held-out results are from a small MovieLens benchmark (see [Results](#results)); a model will be chosen for serving only after a run on the Netflix Prize dataset.

## Repository layout

| Folder | Contents |
|---|---|
| `src/movie_recommender/` | The package: data processing, models, evaluation, pipeline, inference and API |
| `configs/` | YAML run configurations |
| `tests/` | Pytest suite |
| `scripts/` | Synthetic demo-data generator |
| [`ArchitectureDocumentation/`](ArchitectureDocumentation/) | Architecture document, model benchmark, model parameters, validation results and benchmark scripts |
| [`web/reelhouse/`](web/reelhouse/) | Reelhouse, a streaming-style demo front end driven by the trained models |
| `docs/` | Earlier architecture notes |
| `notebooks/` | Exploratory notebooks |
| `data/`, `models/` | Local data and trained artifacts (not committed) |

## What it does

Given historical movie ratings, the system:

- Recommends unseen movies for users.
- Retrieves similar movies.
- Handles new users and unknown movies using popularity fallback.

## Dataset

Supports:

- **Netflix Prize:** `combined_data_1.txt`–`combined_data_4.txt`
- **Canonical CSV:** `user_id,item_id,rating,timestamp`

Input data is validated, deduplicated, and split chronologically into train/validation/test sets.

## Models

| Model | Purpose | Cold Start |
|---|---|---|
| Smoothed Popularity | Benchmark & fallback | Popularity ranking |
| Item-KNN | Item similarity | Global mean |
| Biased Matrix Factorization | Latent-factor baseline | Global mean |
| NeuMF | Neural collaborative filtering | Popularity fallback |

NeuMF learns from positive interactions and sampled negatives that are absent from each user's training history.

## Pipeline

```text
Raw Data
   ↓
Validation & Deduplication
   ↓
Chronological Split
   ↓
Train Models
   ↓
Versioned Model Bundle
   ↓
Evaluate
   ↓
FastAPI Inference
```

## Training

```bash
python -m movie_recommender preprocess --config configs/baseline.yaml
python -m movie_recommender train --config configs/baseline.yaml
```

Creates:

```text
models/recommender_bundle.joblib
```

Training uses **train.csv only**.

## Evaluation

```bash
python -m movie_recommender evaluate --config configs/baseline.yaml --split validation
python -m movie_recommender evaluate --config configs/baseline.yaml --split test
```

Metrics include:

- RMSE
- MAE
- Precision@K
- Recall@K
- NDCG@K
- Hit Rate@K

Validation is used for model/configuration selection; the test set is used once for final evaluation.

## Results

A first benchmark ran all four models, untuned, on 62,518 [MovieLens](https://grouplens.org/datasets/movielens/) ratings (movies with 25+ ratings, 80/10/10 chronological split).

| Model | Validation RMSE | Test RMSE | Test hit rate@10 |
|---|---:|---:|---:|
| Popularity | **0.985** | **0.973** | 33% |
| Matrix factorization | 0.996 | 1.016 | 27% |
| Item-KNN | 1.002 | 1.024 | **40%** |
| NeuMF | 1.031 | 1.041 | 20% |

Popularity leads because most held-out raters are new users, and ranking metrics rest on only 15–17 users, so no personalized model is chosen from this run. Full results, costs and caveats: [Model training benchmark](ArchitectureDocumentation/model-benchmark-movielens.md).

## Documentation

All design and evaluation documents are in [`ArchitectureDocumentation/`](ArchitectureDocumentation/):

| Document | What it covers |
|---|---|
| [System architecture](ArchitectureDocumentation/system-architecture.md) | Offline pipeline, models, artifacts, API, configuration, deployment, leakage controls, known technical debt |
| [Model benchmark](ArchitectureDocumentation/model-benchmark-movielens.md) | Validation and test accuracy, top-10 ranking, training and serving cost, seed stability |
| [Model parameters](ArchitectureDocumentation/model-parameters/) | Every hyperparameter used, and the exact run config |
| [Validation](ArchitectureDocumentation/validation/) | Validation settings, split sizes and per-model comparison CSVs |
| [Benchmarking](ArchitectureDocumentation/benchmarking/) | Raw timing and seed measurements, plus scripts to reproduce the run |

## API

Start the API:

```bash
uvicorn movie_recommender.api:app --host 0.0.0.0 --port 8000
```

Example endpoints:

```text
GET /health
GET /v1/users/{user_id}/recommendations?k=10
GET /v1/movies/{movie_id}/similar?k=10
```

The API loads the frozen model bundle at startup and **never trains or preprocesses data during requests**.

## Deployment

```bash
docker compose up --build
```

The CPU-oriented Docker deployment mounts configuration and model artifacts at runtime.

## Serving Policy

Current policy:

1. Known user + NeuMF → personalized recommendations.
2. Known movie + NeuMF → embedding-based similar movies.
3. Otherwise → popularity fallback.

No model is currently designated as the final/best model. The MovieLens benchmark is too small to choose one (see [Results](#results)).

## Demo front end

[`web/reelhouse/`](web/reelhouse/) is Reelhouse, a static streaming-style app whose rows come from the trained MovieLens models. It has viewer profiles, top picks, "because you loved" rows, watch history, genre shelves, search and "more like this". Its `data.json` is built locally with `build_data.py` and not committed, because MovieLens data may not be redistributed. Setup steps are in its [README](web/reelhouse/README.md).

## Limitations

- No real-time behavioral or exposure data.
- No catalog metadata/content features.
- KNN is a clarity-first implementation.
- NeuMF uses uniform negative sampling.
- No authentication, monitoring, experiment tracking, or model registry.

## Future Work

- ANN/sparse candidate retrieval.
- Content + collaborative hybrid models.
- Exposure-aware negatives and temporal evaluation.
- Experiment tracking and model versioning.
- Monitoring, authentication, rate limiting, and observability.
- Diversity, novelty, coverage, fairness, and latency evaluation.

## Verification

```bash
pytest
```

Tests cover preprocessing, deterministic workflows, evaluation, cold-start behavior, API startup, and input validation.
