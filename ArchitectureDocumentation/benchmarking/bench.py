"""Benchmark fit time, prediction cost, model size and seed variance of the four models.

Trains every model three times (seeds 42, 7, 2024) on train.csv and records, per run:
fit time, time to score the test split, top-10 latency (seed 42 only, 50 most active
users), pickled model size, and validation and test RMSE.

Usage (after preprocess has written the splits):
    python ArchitectureDocumentation/benchmarking/bench.py \
        ArchitectureDocumentation/model-parameters/movielens.yaml \
        ArchitectureDocumentation/benchmarking/benchmark_runs.json
"""
import json, sys, time, pickle, logging
logging.disable(logging.CRITICAL)
import numpy as np, pandas as pd, torch
from pathlib import Path
from movie_recommender.config import load_config
from movie_recommender.models.registry import build_baselines
torch.set_num_threads(8)
cfg = load_config(sys.argv[1]); out = sys.argv[2]
d = Path(cfg.data.processed_dir)
tr, va, te = (pd.read_csv(d / f"{s}.csv") for s in ("train", "validation", "test"))
users = tr.user_id.value_counts().index[:50]
seen = tr.groupby("user_id").item_id.apply(set)
rows = []
for seed in (42, 7, 2024):
    import dataclasses; scfg = dataclasses.replace(cfg, seed=seed)
    for name, m in build_baselines(scfg).items():
        t0 = time.perf_counter(); m.fit(tr); fit = time.perf_counter() - t0
        t0 = time.perf_counter(); p = np.asarray(m.predict(te), dtype=float); pred = time.perf_counter() - t0
        pv = np.asarray(m.predict(va), dtype=float)
        rec_ms = None
        if seed == 42:
            t0 = time.perf_counter()
            for u in users: m.recommend(u, seen[u], 10)
            rec_ms = (time.perf_counter() - t0) / len(users) * 1000
        rows.append({"model": name, "seed": seed, "fit_s": round(fit, 2), "predict_test_s": round(pred, 3),
                     "test_rows": len(te), "recommend_ms_per_user": None if rec_ms is None else round(rec_ms, 1),
                     "size_mb": round(len(pickle.dumps(m)) / 1e6, 2),
                     "val_rmse": round(float(np.sqrt(np.mean((pv - va.rating) ** 2))), 4),
                     "test_rmse": round(float(np.sqrt(np.mean((p - te.rating) ** 2))), 4)})
        print(rows[-1], flush=True)
json.dump(rows, open(out, "w"), indent=1)
