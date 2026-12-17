# Architecture documentation

Design and evaluation documents for the movie recommender.

| Document | What it covers |
| --- | --- |
| [System architecture](system-architecture.md) | Offline pipeline, models, artifacts, serving API, configuration, deployment, leakage controls and known technical debt |
| [Model training benchmark: MovieLens](model-benchmark-movielens.md) | Validation and test accuracy, top-10 ranking quality, training and serving cost, and seed stability for all four models |
| [model-parameters/](model-parameters/) | Every hyperparameter used in the benchmark run, and the run's config file |
| [validation/](validation/) | Validation settings, split sizes and the per-model comparison CSVs for validation and test |
| [benchmarking/](benchmarking/) | Raw timing and seed measurements, plus the scripts to reproduce the run |

Diagrams use [Mermaid](https://mermaid.js.org/), which GitHub renders in place.
