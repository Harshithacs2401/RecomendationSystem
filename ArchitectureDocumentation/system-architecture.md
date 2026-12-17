# Movie recommender: system architecture

*Last updated 2026-12-17 · describes commit `6ff43ce`*

The system has two halves that share only a saved model bundle. An **offline pipeline** turns raw ratings into a trained, evaluated bundle. An **online API** loads that bundle once and serves recommendations without ever training. This boundary is the main design decision: it keeps held-out data out of training and keeps serving independent of training code.

```mermaid
flowchart LR
    subgraph Offline["Offline pipeline (CLI: python -m movie_recommender)"]
        R[(Raw ratings<br/>Netflix Prize or CSV)] --> P[preprocess<br/>validate, dedupe,<br/>time split]
        P --> TR[(train.csv)]
        P --> VA[(validation.csv)]
        P --> TE[(test.csv)]
        TR --> T[train<br/>fit 4 models]
        T --> B[(recommender_bundle.joblib)]
        B --> E[evaluate]
        VA --> E
        TE --> E
        E --> C[(validation_ / test_<br/>comparison.csv)]
    end
    subgraph Online["Online serving (FastAPI)"]
        B -. loaded once at startup .-> S[RecommendationService]
        S --> API[REST API /v1]
    end
    Client([Client or browser]) --> API
```

## Repository layout

| Path | What it holds |
| --- | --- |
| `src/movie_recommender/` | The installable package (`pyproject.toml`, `src/` layout) |
| `src/movie_recommender/data/` | Ingestion, validation and chronological splitting |
| `src/movie_recommender/models/` | Model implementations and the model registry |
| `src/movie_recommender/evaluation/` | Rating and ranking metrics, comparison tables |
| `src/movie_recommender/pipeline.py` | The preprocess, train, evaluate and serve workflows |
| `src/movie_recommender/inference.py` | Serving logic: seen-item filtering and cold-start fallback |
| `src/movie_recommender/api.py` | FastAPI app, request validation and response schemas |
| `src/movie_recommender/__main__.py` | CLI entry point |
| `configs/` | YAML run configurations (`baseline.yaml`, `baseline_2.yaml`, `demo.yaml`) |
| `data/raw/`, `data/processed/` | Input data and generated splits (not committed) |
| `models/` | Trained bundles and evaluation CSVs (not committed) |
| `scripts/generate_demo_data.py` | Writes a small synthetic dataset for smoke tests |
| `tests/` | Pytest suite |
| `Dockerfile`, `docker-compose.yml` | CPU serving container |
| `notebooks/` | Exploratory work; not used by the package |

## Offline pipeline

Each stage is a CLI command. Stages communicate only through files on disk, so each can be rerun and tested on its own.

```text
python -m movie_recommender preprocess --config <file>
python -m movie_recommender train      --config <file>
python -m movie_recommender evaluate   --config <file> --split validation|test
python -m movie_recommender recommend  --config <file> --user-id <id> [--k N]
python -m movie_recommender similar-movies --config <file> --item-id <id> [--k N]
```

### 1. Preprocess (`data/preprocessing.py`)

- **Input formats** (`data.source_format`):
  - `netflix_prize`: the `combined_data_*.txt` files, where `MovieID:` lines start a block of `user,rating,date` rows.
  - `canonical_csv`: a CSV with `user_id, item_id, rating, timestamp`. Columns named `UserID`, `MovieID` and `Rating` are renamed on load.
- **Validation:** drops rows with a missing value, an unparseable timestamp or a rating outside `[rating_min, rating_max]`, and logs the count. Exact repeats of (user, item, timestamp) are removed, keeping the last.
- **Split:** all interactions are sorted by timestamp and cut once. The oldest `1 − validation_fraction − test_fraction` go to train, then validation, then test. The default is 80/10/10.
- **Output:** `train.csv`, `validation.csv` and `test.csv` in `data.processed_dir`.

Because the split is one global time cut, nothing in train is newer than anything in validation or test. The cost is that many held-out users are new users with no training history.

### 2. Train (`pipeline.train`, `models/registry.py`)

`train` reads **only** `train.csv`. `build_baselines` creates the four models from config with a shared seed, fits each in turn, and saves one bundle.

| Model | Class | Learns | Used for |
| --- | --- | --- | --- |
| Popularity | `PopularityRecommender` | Each movie's average rating, shrunk toward the global mean by `regularization` | Cold-start fallback and benchmark |
| Item-KNN | `ItemKNNRecommender` | Cosine similarity between movies, from a dense user × movie rating matrix | Benchmark |
| Matrix factorization | `MatrixFactorizationRecommender` | Global mean, user and movie biases, and latent factors, trained by SGD in NumPy | Benchmark |
| NeuMF | `NeuralCollaborativeFilteringRecommender` | GMF and MLP towers in PyTorch, trained on implicit feedback with sampled negatives | **Serving** (recommendations and similar movies) |

Every model implements the same interface, which the evaluation and serving layers depend on:

```python
fit(interactions: DataFrame) -> self
predict(interactions: DataFrame) -> ndarray          # star rating per row
recommend(user_id, seen_item_ids: set, k: int) -> list[(item_id, score)]
```

NeuMF also has `similar_items(item_id, k)`, which returns movies nearest in its GMF item embedding by cosine similarity.

**NeuMF training:** ratings at or above `implicit_positive_rating` (4.0) are positives. For each positive, `negative_samples_per_positive` movies are drawn uniformly from movies the user has not rated in training. The network is trained with binary cross-entropy and Adam. To predict a star rating, its probability is mapped linearly onto `[rating_min, rating_max]`.

PyTorch is optional at import time: without it, the registry logs a warning and skips NeuMF, and serving falls back to popularity.

### 3. Evaluate (`pipeline.evaluate`, `evaluation/`)

`evaluate` loads the frozen bundle and one held-out split. It never calls `fit`.

| Metric | Definition | Who is scored |
| --- | --- | --- |
| RMSE, MAE | Error between predicted and held-out star ratings | Every held-out rating |
| Precision@K | Hits in the top K ÷ K | Users in both train and the held-out split who rated something ≥ `relevant_rating_min` |
| Recall@K | Hits in the top K ÷ that user's relevant held-out movies | Same |
| NDCG@K | Discounted gain of hits by rank, normalised by the ideal ordering | Same |
| Hit rate@K | Share of users with at least one hit | Same |

Top-K lists exclude movies the user already rated in training. Output is one row per model, sorted by RMSE, written to `<results_dir>/<split>_comparison.csv`. Validation is for choosing models and settings; test is meant to be read once at the end.

## Artifacts and data contracts

| Artifact | Producer | Consumer | Contents |
| --- | --- | --- | --- |
| `data/processed/*/train.csv` (and validation, test) | preprocess | train, evaluate | `user_id, item_id, rating, timestamp` (UTC) |
| `models/recommender_bundle.joblib` | train | evaluate, API, CLI | `{"models": {name: fitted model}, "train_interactions": DataFrame, "seed": int}` |
| `models/evaluations/<split>_comparison.csv` | evaluate | People, reports | `model, split, rmse, mae, precision_at_k, recall_at_k, ndcg_at_k, hit_rate_at_k, evaluated_users, k, relevant_rating_min` |

The bundle stores the training interactions so the server can filter out movies a user has already seen. The bundle is a pickle: load only bundles you produced yourself.

## Online serving

### Startup

`api.create_app` reads the config named by `MOVIE_RECOMMENDER_CONFIG` (default `configs/baseline.yaml`). In its lifespan hook it loads the bundle once and builds a `RecommendationService`. If loading fails, startup fails. Requests that arrive before the service is ready get `503`.

### Request decision flow (`inference.RecommendationService`)

```mermaid
flowchart TD
    A[GET /v1/users/id/recommendations] --> B{NeuMF in bundle?}
    B -- no --> F[Popularity top-K<br/>excluding seen movies<br/>strategy: popularity_fallback]
    B -- yes --> C{Known user?<br/>NeuMF returns results}
    C -- yes --> D[NeuMF top-K<br/>excluding seen movies<br/>strategy: neumf]
    C -- no --> F
    G[GET /v1/movies/id/similar] --> H{NeuMF knows this movie?}
    H -- yes --> I[Nearest movies in GMF embedding<br/>strategy: embedding_similarity]
    H -- no --> J[Most popular movies, excluding this one<br/>strategy: popularity_fallback]
```

IDs arrive as strings and are mapped back to the IDs used in training, so numeric IDs such as `356` resolve correctly. Every result carries its `strategy`, so clients can tell personalised results from fallback ones.

### API

| Method and path | Purpose | Parameters | Response |
| --- | --- | --- | --- |
| `GET /health` | Readiness check | — | `{status, model_path}`; `503` until the bundle is loaded |
| `GET /v1/users/{user_id}/recommendations` | Top-K unseen movies for a user | `user_id` 1–256 chars; `k` 1–100, default 10 | `{user_id, k, cold_start, recommendations: [{item_id, score, strategy}]}` |
| `GET /v1/movies/{item_id}/similar` | Movies similar to a movie | `item_id` 1–256 chars; `k` 1–100, default 10 | `{item_id, k, known_movie, movies: [{item_id, score, strategy}]}` |
| `GET /` | Small built-in HTML page for trying both endpoints | — | HTML |
| `GET /docs` | OpenAPI explorer (FastAPI default) | — | HTML |

Invalid parameters return `422` with a `detail` message. Response models forbid extra fields, so the schema is the contract.

## Configuration

One YAML file drives a whole run; `config.load_config` parses it into frozen dataclasses and rejects unknown source formats.

| Section | Keys | Notes |
| --- | --- | --- |
| `data` | `source_format`, `raw_path`, `processed_dir`, `validation_fraction`, `test_fraction`, `rating_min`, `rating_max`, `netflix_files` | `netflix_files` only for `netflix_prize` |
| `seed` | integer | Seeds MF and NeuMF (NumPy and PyTorch) |
| `models.popularity` | `regularization`, `min_item_ratings` | |
| `models.collaborative_filtering` | `neighborhood_size`, `min_item_ratings` | Item-KNN |
| `models.matrix_factorization` | `factors`, `epochs`, `learning_rate`, `regularization` | |
| `models.neural_collaborative_filtering` | `embedding_dim`, `mlp_layers`, `epochs`, `batch_size`, `learning_rate`, `negative_samples_per_positive`, `implicit_positive_rating` | |
| `artifacts` | `model_path` | Where the bundle is written and read |
| `evaluation` | `recommendation_k`, `relevant_rating_min`, `results_dir` | |

| Config file | Data |
| --- | --- |
| `configs/baseline.yaml` | MovieLens-style CSV at `data/raw/ratings.csv` |
| `configs/baseline_2.yaml` | Netflix Prize files in `data/raw/` |
| `configs/demo.yaml` | Synthetic data from `scripts/generate_demo_data.py`, small model sizes |

## Deployment

The Docker image is for **serving only**. It installs CPU-only PyTorch, copies `src/` and `configs/`, runs as a non-root `app` user, and starts Uvicorn on port 8000. Data, models and tests are excluded by `.dockerignore`.

`docker compose up --build` mounts `./configs` and `./models` read-only. The bundle is never baked into the image, so a new model ships by replacing the mounted file and restarting the container. Compose polls `/health` every 30 seconds and marks the container unhealthy after 3 failures; the `unless-stopped` policy restarts it if the server process exits. An unhealthy container is not restarted automatically.

Training is run outside the container, from the CLI.

## Leakage controls

| Risk | Control |
| --- | --- |
| Future ratings leak into training | One global time cut; `train` reads only `train.csv` |
| Held-out labels reach models during evaluation | `build_comparison_table` only calls `predict` and `recommend`, never `fit` |
| Ranking metrics reward already-seen movies | Seen sets come from training interactions and are excluded from every top-K |
| NeuMF negatives include held-out positives | Negatives are sampled only from movies absent from the user's training history |
| Serving retrains on live traffic | The API only loads the bundle; there is no training path in `api.py` or `inference.py` |

## Testing

`pytest` runs 11 tests in `tests/`: preprocessing and splitting, metrics, bias model, NeuMF fit and recommend, pipeline end to end on generated data, inference fallback, and API startup, validation and responses (FastAPI `TestClient`). All 11 passed on 2026-12-17.

## Known limitations and technical debt

| Area | Issue | Effect | Suggested fix |
| --- | --- | --- | --- |
| Ingestion | The CSV loader renames `UserID` and `MovieID`, but not MovieLens' `userId` and `movieId` | MovieLens files must be converted before use | Map both spellings in `load_canonical_csv` |
| Splitting | One global time cut | Most held-out users are cold-start users; only 15–17 users get ranking metrics on MovieLens | Add a per-user "leave latest out" split |
| Scale | Item-KNN builds dense user × movie and movie × movie matrices | Memory grows with users × movies and with movies²; not viable at Netflix Prize scale | Sparse matrices or approximate nearest-neighbour search |
| Serving latency | NeuMF scores candidate movies one at a time in Python | About 76 ms per top-10 list on 1,040 movies | Score all candidates in one batched forward pass |
| Speed | MF trains with a pure-Python SGD loop | About 6 s for 50,000 ratings; slow at scale | Vectorise, or use an ALS library |
| Dead code | `data/preprocessing2.py`, `features/aggregates.py` and `models/bias.py` are not used by the pipeline | Confusing to new contributors | Delete, or wire into the registry and tests |
| API page | The built-in page at `/` uses `demo-user-01` as its example ID | Misleading with real data | Take the example from the loaded bundle |
| Artifacts | The bundle is a pickle on local disk with no version metadata | No model registry, lineage or safe loading | Add a manifest (data hash, config, commit) and an artifact store |
| Operations | No authentication, rate limiting, metrics or tracing | Not ready for public traffic | Add them before any exposed deployment |

## Related documents

- [Model training benchmark: MovieLens](model-benchmark-movielens.md): accuracy, ranking and cost results for all four models.
- [`docs/architecture.md`](../docs/architecture.md): the earlier, shorter architecture notes.
