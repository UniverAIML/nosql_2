"""Порівняння cls vs mean pooling для specter2. Разовий експеримент, не частина здачі."""
import sys
sys.path.insert(0, "scripts")

import numpy as np
import pandas as pd
from common import load_model, make_text

N_DOCS = 3000
N_QUERIES = 300
SEED = 100

df = pd.read_parquet("data/arxiv_subset.parquet").sample(N_DOCS, random_state=SEED).reset_index(drop=True)
docs = [make_text(t, a) for t, a in zip(df["title"], df["abstract"])]

rng = np.random.default_rng(SEED)
q_idx = rng.choice(len(df), N_QUERIES, replace=False)
title_queries = [df["title"][i] for i in q_idx]

demo_queries = [
    ("teaching machines to recognize objects in pictures", "cs.CV"),
    ("BERT fine-tuning for text classification", "cs.CL"),
    ("reinforcement learning for robot control", "cs.LG/cs.RO"),
    ("detecting emotions and opinions in text", "cs.CL"),
]

results = {}
for pooling in ("mean", "cls"):
    model = load_model(pooling)
    D = model.encode(docs, batch_size=64, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=True)
    Q = model.encode(title_queries, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    S = Q @ D.T
    ranks = []
    for row, gold in zip(S, q_idx):
        order = np.argsort(-row)
        ranks.append(int(np.where(order == gold)[0][0]) + 1)
    ranks = np.array(ranks)
    mrr = float(np.mean(1.0 / ranks))
    results[pooling] = dict(
        mrr=mrr,
        top1=float(np.mean(ranks == 1)),
        top5=float(np.mean(ranks <= 5)),
    )

    DQ = model.encode([q for q, _ in demo_queries], normalize_embeddings=True, convert_to_numpy=True)
    print(f"\n===== пулінг {pooling} =====")
    print(f"MRR {mrr:.3f}  top1 {results[pooling]['top1']:.3f}  top5 {results[pooling]['top5']:.3f}")
    for (q, expected), row in zip(demo_queries, DQ @ D.T):
        top = np.argsort(-row)[:5]
        print(f"\nзапит: {q}  (очікуємо {expected})")
        for i in top:
            print(f"   {row[i]:.3f}  [{df['category'][i]}] {df['title'][i][:75]}")

print("\n\n===== підсумок =====")
for p, r in results.items():
    print(f"{p:5s}  MRR {r['mrr']:.3f}  top1 {r['top1']:.3f}  top5 {r['top5']:.3f}")
