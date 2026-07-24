"""
Крок 4. Пошук по індексу Pinecone плюс порівняння метрик на локальних векторах.

Три речі по черзі.
1. Чистий семантичний пошук, без жодних фільтрів.
2. Пошук з фільтрами по року і категорії, два різні приклади.
3. Cosine, dot product і L2 на тих самих локальних ембеддингах, щоб побачити
   чи взагалі відрізняється порядок видачі.
"""

import os
from datetime import date

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone

from common import EMBEDDINGS_FILE, INDEX_NAME, MODEL_NAME, PARQUET_FILE, POOLING, load_model

load_dotenv()

TOP_K = 5
CURRENT_YEAR = date.today().year

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = load_model()
df = pd.read_parquet(PARQUET_FILE)   # тут лежить повний abstract
by_arxiv_id = df.set_index("id")


def encode_query(text: str) -> list[float]:
    """Запит кодуємо тією ж моделлю і теж нормалізуємо, інакше скор попливе."""
    vec = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    return vec.tolist()


def show(matches, note: str = "") -> None:
    if not matches:
        print("   нічого не знайшлось")
        return
    for rank, m in enumerate(matches, 1):
        meta = m["metadata"]
        # повний abstract беремо з parquet за arxiv_id, якщо його там раптом немає
        # (напр. індекс щойно перезалили і ще не консистентний) - падаємо на обрізаний
        if meta["arxiv_id"] in by_arxiv_id.index:
            full_abstract = by_arxiv_id.loc[meta["arxiv_id"], "abstract"]
        else:
            full_abstract = meta.get("abstract", "")
        print(f"\n{rank}. [{m['score']:.4f}] {meta['title']}")
        print(f"   {meta['category']}, {int(meta['year'])}, {meta['authors'][:60]}")
        print(f"   {full_abstract[:200]}...")
    if note:
        print(f"\n   {note}")


def search(query: str, top_k: int = TOP_K, flt: dict | None = None):
    res = index.query(
        vector=encode_query(query),
        top_k=top_k,
        include_metadata=True,
        filter=flt,
    )
    # Pinecone і так має вертати за спаданням скору, але на щойно створеному
    # індексі бачив і непосортовану видачу, тому сортуємо самі, про всяк випадок
    return sorted(res["matches"], key=lambda m: -m["score"])


print(f"Модель {MODEL_NAME}, пулінг {POOLING}, індекс {INDEX_NAME}")

# --- 1. чистий семантичний пошук -------------------------------------------
QUERY = "teaching machines to recognize objects in pictures"
print("\n" + "=" * 78)
print("1. СЕМАНТИЧНИЙ ПОШУК БЕЗ ФІЛЬТРІВ")
print(f"запит: {QUERY}")
print("=" * 78)
show(search(QUERY))

# --- 2. пошук з фільтрами ---------------------------------------------------
RL_QUERY = "reinforcement learning"

print("\n" + "=" * 78)
print("2. ПОШУК З ФІЛЬТРАМИ")
print("=" * 78)

filter_a = {"year": {"$gte": CURRENT_YEAR - 5}, "category": {"$eq": "cs.LG"}}
print(f"\nПриклад A. запит '{RL_QUERY}', фільтр {filter_a}")
hits_a = search(RL_QUERY, flt=filter_a)
show(hits_a)

filter_b = {"year": {"$lt": 2015}}
print(f"\n\nПриклад B. запит '{RL_QUERY}', фільтр {filter_b}, категорія будь-яка")
hits_b = search(RL_QUERY, flt=filter_b)
show(hits_b)

years_a = [int(m["metadata"]["year"]) for m in hits_a]
years_b = [int(m["metadata"]["year"]) for m in hits_b]
cats_b = sorted({m["metadata"]["category"] for m in hits_b})
overlap = {m["id"] for m in hits_a} & {m["id"] for m in hits_b}
print("\n\nЩо змінилось")
print(f"   A, роки {years_a}, всі cs.LG")
print(f"   B, роки {years_b}, категорії {cats_b}")
print(f"   спільних статей у двох видачах {len(overlap)}")

# --- 3. порівняння метрик на локальних ембеддингах ---------------------------
print("\n" + "=" * 78)
print("3. COSINE vs DOT PRODUCT vs L2 НА ЛОКАЛЬНИХ ЕМБЕДДИНГАХ")
print(f"запит: {QUERY}")
print("=" * 78)

E = np.load(EMBEDDINGS_FILE)
q = np.array(encode_query(QUERY), dtype=E.dtype)

dot = E @ q
cosine = (E @ q) / (np.linalg.norm(E, axis=1) * np.linalg.norm(q))
l2 = np.linalg.norm(E - q, axis=1)

top_cos = np.argsort(-cosine)[:TOP_K]
top_dot = np.argsort(-dot)[:TOP_K]
top_l2 = np.argsort(l2)[:TOP_K]


def show_local(name: str, idxs, scores, ascending: bool) -> None:
    print(f"\n{name} ({'менше краще' if ascending else 'більше краще'})")
    for rank, i in enumerate(idxs, 1):
        print(f"   {rank}. {scores[i]:.4f}  [{df['category'][i]}, {df['year'][i]}] {df['title'][i][:65]}")


show_local("cosine similarity", top_cos, cosine, ascending=False)
show_local("dot product", top_dot, dot, ascending=False)
show_local("L2 distance", top_l2, l2, ascending=True)

print("\nПеретин топ-5")
print(f"   cosine vs dot  {len(set(top_cos) & set(top_dot))} з {TOP_K}")
print(f"   cosine vs L2   {len(set(top_cos) & set(top_l2))} з {TOP_K}")
print(f"   порядок cosine == dot  {list(top_cos) == list(top_dot)}")
print(f"   порядок cosine == L2   {list(top_cos) == list(top_l2)}")
print(f"\nМаксимальне відхилення норми вектора від 1  "
      f"{float(np.abs(np.linalg.norm(E, axis=1) - 1).max()):.2e}")
