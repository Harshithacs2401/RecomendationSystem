# Validation

Validation settings and held-out results for the MovieLens run of 2026-12-17. The written analysis is in [model-benchmark-movielens.md](../model-benchmark-movielens.md).

## Validation parameters

| Parameter | Value | Where it is set |
| --- | --- | --- |
| Split method | One global chronological cut over all ratings | `data/preprocessing.py` |
| Train / validation / test | 80% / 10% / 10% of ratings | `validation_fraction`, `test_fraction` |
| Rating metrics | RMSE and MAE over every held-out rating | `evaluation/metrics.py` |
| Top-K size (K) | 10 | `evaluation.recommendation_k` |
| Relevant movie | A held-out rating of 4.0 or more | `evaluation.relevant_rating_min` |
| Users scored for ranking | Users in both train and the held-out split with at least one relevant movie | `ranking_metrics` |
| Seen-movie filter | Movies rated in training are excluded from every top-K | `ranking_metrics` |
| Protocol | Validation to compare models and settings; test read once at the end | `pipeline.evaluate --split` |

## Files

| File | Contents |
| --- | --- |
| [split_summary.csv](split_summary.csv) | Ratings, users and movies in each split |
| [validation_comparison.csv](validation_comparison.csv) | All metrics per model on the validation split, as written by `evaluate` |
| [test_comparison.csv](test_comparison.csv) | The same for the test split |

Comparison columns: `model, split, rmse, mae, precision_at_k, recall_at_k, ndcg_at_k, hit_rate_at_k, evaluated_users, k, relevant_rating_min`. Rows are sorted by RMSE.

## Validation results

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Hit rate@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.985 | 0.754 | 0.082 | 0.032 | 0.087 | 35% (6/17) |
| Matrix factorization | 0.996 | 0.788 | 0.041 | 0.011 | 0.047 | 18% (3/17) |
| Item-KNN | 1.002 | 0.792 | 0.071 | 0.027 | 0.074 | 18% (3/17) |
| NeuMF | 1.031 | 0.824 | 0.047 | 0.020 | 0.065 | 29% (5/17) |

Only 17 of the 67 validation users have training history, so ranking metrics rest on those 17.
