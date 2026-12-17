# Model training benchmark: MovieLens

*Run on 2026-12-17 · project commit `6ff43ce`*

## Summary

On 62,518 MovieLens ratings, the untuned Popularity baseline beats all three learned models on both held-out splits. It has the lowest RMSE (0.985 validation, 0.973 test) and leads every validation ranking metric, plus 3 of 4 on test.

- **Accuracy:** Popularity has the lowest error on both splits; NeuMF has the highest.
- **Ranking:** Popularity leads all four validation metrics. On test, Item-KNN has the best hit rate by one user (6 of 15 against 5).
- **Cost:** all four models train in under 9 seconds on a laptop CPU. NeuMF needs 76 ms per top-10 list, against 0.2 ms for Popularity.
- **Why Popularity wins:** most held-out raters are new users (50 of 67 in validation, 64 of 79 in test). The learned models score them with the global mean; Popularity still uses each movie's average.

**Recommendation:** keep Popularity as the serving fallback, but don't choose a personalized model from this run. First switch to a per-user split, tune MF and NeuMF, and rerun at Netflix Prize scale.

## Setup

| Item | Value |
| --- | --- |
| Dataset | [MovieLens latest-small](https://grouplens.org/datasets/movielens/) (GroupLens Research; Harper & Konstan, 2015) |
| Filter | Movies with 25+ ratings: 62,518 ratings, 610 users, 1,050 movies |
| Split | Chronological across all ratings: oldest 80% train, next 10% validation, newest 10% test |
| Train | 50,014 ratings · 508 users · 1,040 movies |
| Validation | 6,252 ratings · 67 users · 915 movies |
| Test | 6,252 ratings · 79 users · 1,010 movies |
| Relevance for ranking | A held-out rating of 4.0 or more; K = 10 |
| Hardware | Windows 11 laptop, Intel Core 11th gen CPU, 8 logical cores, no GPU |
| Software | Python 3.12.7, PyTorch 2.16.0 (CPU build) |

Models read only `train.csv`. The validation and test files are opened only by the evaluate step, so nothing from the held-out periods reaches training.

## Models

All four models use the small hyperparameters in `configs/demo.yaml`; none were tuned for MovieLens.

| Model | What it learns | Hyperparameters | Unknown user |
| --- | --- | --- | --- |
| Popularity | Each movie's average rating, shrunk toward the global mean | regularization 20, min 2 ratings per movie | Same movie averages |
| Item-KNN | Cosine similarity between movies' rating columns | 20 neighbours, min 2 ratings per movie | Global mean |
| Matrix factorization | User and movie biases plus latent factors, trained by SGD | 16 factors, 10 epochs, learning rate 0.01, L2 0.05 | Global mean |
| NeuMF | GMF and MLP towers on implicit feedback (rating 4.0+ = positive, 1 sampled negative each) | 16-dim embeddings, MLP 32→16, 5 epochs, batch 1,024, Adam lr 0.001 | Global mean; popularity list for recommendations |

NeuMF is trained to rank, not to predict stars. Its RMSE comes from stretching its 0–1 score onto 0.5–5 stars, so its rating error is not a like-for-like comparison.

## Rating accuracy

Lower is better. Best value per column in bold.

| Model | Validation RMSE | Validation MAE | Test RMSE | Test MAE |
| --- | ---: | ---: | ---: | ---: |
| Popularity | **0.985** | **0.754** | **0.973** | **0.752** |
| Matrix factorization | 0.996 | 0.788 | 1.016 | 0.807 |
| Item-KNN | 1.002 | 0.792 | 1.024 | 0.813 |
| NeuMF | 1.031 | 0.824 | 1.041 | 0.834 |

The ranking is the same on both splits and for both metrics. Popularity improves from validation to test; the three learned models get worse by 0.010 to 0.022 RMSE.

## Top-10 ranking quality

Higher is better. Best value per column in bold. Hit rate is also shown as users with a hit out of users scored.

| Model | Split | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Popularity | Validation | **0.082** | **0.032** | **0.087** | **35%** (6/17) |
| NeuMF | Validation | 0.047 | 0.020 | 0.065 | 29% (5/17) |
| Item-KNN | Validation | 0.071 | 0.027 | 0.074 | 18% (3/17) |
| Matrix factorization | Validation | 0.041 | 0.011 | 0.047 | 18% (3/17) |
| Popularity | Test | **0.093** | **0.076** | **0.127** | 33% (5/15) |
| Item-KNN | Test | 0.053 | 0.068 | 0.054 | **40%** (6/15) |
| Matrix factorization | Test | 0.047 | 0.028 | 0.055 | 27% (4/15) |
| NeuMF | Test | 0.053 | 0.029 | 0.075 | 20% (3/15) |

Only users who are in both training and the held-out split can be scored: 17 in validation and 15 in test. With so few, one user changes hit rate by 6 to 7 points, which is larger than most of the gaps here. NeuMF is second on validation hit rate but last on test, another sign that these ranking differences are noise.

## Training and inference cost

| Model | Fit time (s) | Score 6,252 test ratings (s) | Top-10 list (ms per user) | Model size (MB) |
| --- | ---: | ---: | ---: | ---: |
| Popularity | < 0.01 | 0.05 | 0.2 | 0.01 |
| Item-KNN | 0.06 | 0.01 | 16.5 | 6.49 |
| Matrix factorization | 6.3 (6.2–6.4) | 0.01 | 1.5 | 0.26 |
| NeuMF | 6.0 (5.9–8.0) | 0.06 | 75.6 | 0.25 |

- Fit time is the median of seeds 42, 7 and 2024, with the range in brackets. NeuMF's 8.0 s is the first run, which includes PyTorch warm-up.
- Top-10 time is the mean over the 50 most active training users, scoring all 1,040 movies.
- Size is the pickled model alone. Item-KNN stores a dense 1,040 × 1,040 movie-similarity matrix and a dense 508 × 1,040 user-rating matrix, so it grows fastest with the catalog.
- NeuMF serves slowly because it scores movies one at a time in Python; a batched forward pass would cut this sharply.

### Seed stability

| Model | Validation RMSE, 3 seeds | Test RMSE, 3 seeds |
| --- | ---: | ---: |
| Popularity | 0.9854 (deterministic) | 0.9731 (deterministic) |
| Item-KNN | 1.0024 (deterministic) | 1.0241 (deterministic) |
| Matrix factorization | 0.9956–0.9961 | 1.0156–1.0159 |
| NeuMF | 1.0314–1.0353 | 1.0415–1.0442 |

The seed changes RMSE by at most 0.004, much less than the gaps between models.

## Caveats

- **Few scored users for ranking.** Top-10 metrics rest on 17 validation and 15 test users.
- **Global chronological split.** Cutting all ratings at one date makes most held-out raters new users. That tests cold start more than personalization, and favours Popularity.
- **No tuning.** All models ran the small demo settings. MF and NeuMF are probably under-trained; Popularity has almost nothing to tune.
- **Small, filtered data.** About 62,500 ratings, only movies with 25+ ratings. Long-tail behaviour and Netflix Prize scale are not tested.
- **One machine.** Timings come from one laptop with other work running and can vary by 10–30%. Seed spread is measured; the effect of a different split is not.

## Reproduce

The run takes about 2 minutes on a laptop CPU once the data is in place.

1. Download [ml-latest-small](https://grouplens.org/datasets/movielens/) and filter it with [benchmarking/convert_movielens.py](benchmarking/convert_movielens.py), which keeps movies with 25+ ratings. The project's CSV loader reads MovieLens files directly, so this step is only needed to reproduce the filtered dataset used here.
2. Run `preprocess`, `train` and `evaluate` with [model-parameters/movielens.yaml](model-parameters/movielens.yaml), the exact config used here.
3. Run [benchmarking/bench.py](benchmarking/bench.py) for the timing and seed measurements.

The exact commands are in [benchmarking/README.md](benchmarking/README.md). The raw results are stored in [validation/](validation/) and [benchmarking/benchmark_runs.csv](benchmarking/benchmark_runs.csv).

## Next steps

- [x] Store the MovieLens config and the conversion and benchmark scripts, so this run is repeatable
- [ ] Split per user (each user's latest ratings held out) so ranking metrics cover every user
- [ ] Tune MF and NeuMF on validation: factors, epochs, learning rate
- [ ] Batch NeuMF scoring to bring top-10 latency down from 76 ms
- [ ] Rerun on the full Netflix Prize data before choosing a model to serve
