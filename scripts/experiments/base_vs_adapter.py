"""
Порівняння specter2_base без адаптера і з proximity-адаптером allenai/specter2.
Разовий експеримент для README, не частина здачі.

Модель одна й та сама база, різниця тільки в тому, активний proximity-адаптер чи ні.
Пулінг однаковий, CLS плюс L2-нормалізація, щоб чесно.
"""
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

SEED = 100
N_DOCS = 3000
N_QUERIES = 300
BATCH = 32
MAXLEN = 512

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device", device)

df = pd.read_parquet("data/arxiv_subset.parquet").sample(N_DOCS, random_state=SEED).reset_index(drop=True)
docs = [f"{t} [SEP] {a}" for t, a in zip(df["title"], df["abstract"])]

rng = np.random.default_rng(SEED)
q_idx = rng.choice(len(df), N_QUERIES, replace=False)
title_queries = [df["title"][i] for i in q_idx]

demo_queries = [
    ("teaching machines to recognize objects in pictures", "cs.CV"),
    ("BERT fine-tuning for text classification", "cs.CL"),
    ("reinforcement learning for robot control", "cs.LG/cs.RO"),
    ("detecting emotions and opinions in text", "cs.CL"),
]

tok = AutoTokenizer.from_pretrained("allenai/specter2_base")
model = AutoAdapterModel.from_pretrained("allenai/specter2_base")
# адаптер вантажимо ДО переносу на mps, інакше його ваги лишаться на cpu і буде device mismatch
adapter_name = model.load_adapter("allenai/specter2", source="hf", set_active=False)
model = model.to(device).eval()
print("adapter loaded as", adapter_name)


@torch.no_grad()
def encode(texts, use_adapter):
    model.active_adapters = adapter_name if use_adapter else None
    out = []
    for start in range(0, len(texts), BATCH):
        batch = texts[start:start + BATCH]
        enc = tok(batch, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(device)
        res = model(**enc)
        cls = res.last_hidden_state[:, 0, :]           # CLS-токен
        cls = torch.nn.functional.normalize(cls, dim=1)  # L2-норма
        out.append(cls.cpu().numpy())
    return np.vstack(out)


def selfretrieval(D, Q):
    S = Q @ D.T
    ranks = []
    for row, gold in zip(S, q_idx):
        order = np.argsort(-row)
        ranks.append(int(np.where(order == gold)[0][0]) + 1)
    ranks = np.array(ranks)
    return dict(mrr=float(np.mean(1.0 / ranks)),
                top1=float(np.mean(ranks == 1)),
                top5=float(np.mean(ranks <= 5)))


results = {}
for label, use in (("base (без адаптера)", False), ("proximity (allenai/specter2)", True)):
    print(f"\n===== {label} =====")
    D = encode(docs, use)
    Q = encode(title_queries, use)
    m = selfretrieval(D, Q)
    results[label] = m
    print(f"MRR {m['mrr']:.3f}  top1 {m['top1']:.3f}  top5 {m['top5']:.3f}")
    print(f"скор релевантних, діапазон S по 4 демо-запитах")
    DQ = encode([q for q, _ in demo_queries], use)
    for (q, expected), row in zip(demo_queries, DQ @ D.T):
        top = np.argsort(-row)[:5]
        cats = [df["category"][i] for i in top]
        print(f"\nзапит: {q}  (очікуємо {expected})")
        print(f"   скори топ-5: {[round(float(row[i]),3) for i in top]}, категорії {cats}")
        for i in top[:3]:
            print(f"      {row[i]:.3f} [{df['category'][i]}] {df['title'][i][:70]}")

print("\n\n===== підсумок self-retrieval =====")
for label, m in results.items():
    print(f"{label:32s}  MRR {m['mrr']:.3f}  top1 {m['top1']:.3f}  top5 {m['top5']:.3f}")
