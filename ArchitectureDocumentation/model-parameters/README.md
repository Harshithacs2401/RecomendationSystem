# Model parameters

The hyperparameters used for the MovieLens benchmark run of 2026-12-17. The full run configuration is [movielens.yaml](movielens.yaml). It is `configs/demo.yaml` with the data paths changed, `rating_min` set to 0.5 (MovieLens uses half stars), K set to 10 and the NeuMF batch size raised to 1,024. **None of these values were tuned.**

All four models share `seed: 42`. The benchmark also retrained MF and NeuMF with seeds 7 and 2024; Popularity and Item-KNN are deterministic.

## Popularity (`PopularityRecommender`)

| Parameter | Value | Meaning |
| --- | ---: | --- |
| `regularization` | 20.0 | Pseudo-ratings at the global mean added to each movie's average; shrinks movies with few ratings toward the mean |
| `min_item_ratings` | 2 | Movies with fewer training ratings are not scored |

## Item-KNN (`ItemKNNRecommender`)

| Parameter | Value | Meaning |
| --- | ---: | --- |
| `neighborhood_size` | 20 | Number of the user's most similar rated movies used to predict a rating |
| `min_item_ratings` | 2 | Movies with fewer training ratings are left out of the similarity matrix |

Similarity is cosine over raw rating columns. Unknown users or movies get the global mean.

## Matrix factorization (`MatrixFactorizationRecommender`)

| Parameter | Value | Meaning |
| --- | ---: | --- |
| `factors` | 16 | Latent dimensions per user and per movie |
| `epochs` | 10 | Passes of stochastic gradient descent over the training ratings |
| `learning_rate` | 0.01 | SGD step size |
| `regularization` | 0.05 | L2 penalty on biases and factors |

Factors start from a normal distribution with standard deviation 0.1; biases start at zero.

## NeuMF (`NeuralCollaborativeFilteringRecommender`)

| Parameter | Value | Meaning |
| --- | ---: | --- |
| `embedding_dim` | 16 | Size of each of the four embeddings (GMF and MLP, user and movie) |
| `mlp_layers` | [32, 16] | Hidden layer widths of the MLP tower, each followed by ReLU |
| `epochs` | 5 | Passes over positives plus sampled negatives |
| `batch_size` | 1,024 | Examples per Adam step |
| `learning_rate` | 0.001 | Adam step size |
| `negative_samples_per_positive` | 1 | Unrated movies sampled as negatives for each positive |
| `implicit_positive_rating` | 4.0 | Training ratings at or above this count as positives |

Loss is binary cross-entropy on logits. To predict a star rating, the output probability is mapped linearly onto 0.5–5.

## Data settings that affect the models

| Parameter | Value |
| --- | ---: |
| `rating_min` / `rating_max` | 0.5 / 5.0 |
| `validation_fraction` / `test_fraction` | 0.10 / 0.10 |
| Movies kept | 25+ ratings in the full dataset (applied when converting MovieLens) |
