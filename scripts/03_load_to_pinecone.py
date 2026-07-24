"""
Крок 3. Створюємо індекс у Pinecone і заливаємо туди вектори з метаданими.

Метрику ставимо cosine. Вектори у нас нормалізовані, тому cosine і dotproduct
дадуть однаковий порядок видачі, але cosine явніше показує намір, та й скор
одразу читається як число від -1 до 1.

Абстракт у метаданих ріжемо до 500 символів, бо Pinecone тримає ліміт 40 KB
на метадані одного вектора. Повний текст лишається в parquet і підтягується
за arxiv_id вже після пошуку.
"""

import os
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

from common import EMBEDDINGS_FILE, IDS_FILE, INDEX_NAME, PARQUET_FILE, VECTOR_DIM, wait_for_count

load_dotenv()

BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів
METRIC = "cosine"
CLOUD = "aws"
REGION = "us-east-1"   # безкоштовний Starter живе саме тут

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])


def ensure_fresh_index(name: str) -> None:
    """
    Робимо чистий індекс. Якщо старий існує, зносимо його і створюємо наново.
    Причина не косметична, upsert поверх старого корпусу консистентний не миттєво,
    і запит одразу після нього може влучити в ще не перезаписаний старий вектор
    з чужим arxiv_id. Мене це вже кусало, тому простіше почати з нуля.
    """
    if name in [ix["name"] for ix in pc.list_indexes()]:
        print(f"Індекс {name} вже є, зношу для чистого перезаливу")
        pc.delete_index(name)
        while name in [ix["name"] for ix in pc.list_indexes()]:
            time.sleep(1)
    print(f"Створюю індекс {name}, розмірність {VECTOR_DIM}, метрика {METRIC}")
    pc.create_index(name=name, dimension=VECTOR_DIM, metric=METRIC,
                    spec=ServerlessSpec(cloud=CLOUD, region=REGION))
    while not pc.describe_index(name).status["ready"]:
        time.sleep(1)
    print("Індекс готовий")


ensure_fresh_index(INDEX_NAME)
index = pc.Index(INDEX_NAME)

df = pd.read_parquet(PARQUET_FILE)
embeddings = np.load(EMBEDDINGS_FILE)
ids = np.load(IDS_FILE, allow_pickle=True)
assert len(df) == len(embeddings), "кількість статей і векторів не збігається"
assert embeddings.shape[1] == VECTOR_DIM, f"очікував {VECTOR_DIM} вимірів"
# головна перевірка вирівнювання, id з кроку 02 мусять збігатись з parquet.
# без неї стара embeddings.npy від іншої вибірки тихо приліпиться до чужих метаданих
assert list(ids) == list(df["id"]), "порядок id у embeddings не збігається з parquet, перезапустіть 02"

print(f"Заливаю {len(df)} векторів батчами по {BATCH_SIZE}")

for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Upsert"):
    chunk = df.iloc[start:start + BATCH_SIZE]
    vectors = []
    for offset, (_, row) in enumerate(chunk.iterrows()):
        i = start + offset
        vectors.append({
            "id": f"paper_{i}",
            "values": embeddings[i].tolist(),
            "metadata": {
                "arxiv_id": row["id"],
                "title": row["title"],
                "abstract": row["abstract"][:500],
                "authors": row["authors"][:200],
                "year": int(row["year"]),
                "category": row["category"],
            },
        })
    index.upsert(vectors=vectors)

# замість сліпого sleep крутимось поки лічильник не зійдеться, так надійніше
count = wait_for_count(index, len(df))
stats = index.describe_index_stats()
print(f"\nВекторів в індексі {stats['total_vector_count']}")
print(f"Розмірність {stats['dimension']}, заповненість {stats.get('index_fullness', 0)}")
