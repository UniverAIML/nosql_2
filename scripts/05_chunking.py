"""
Крок 5. Розбиваємо найдовші анотації на чанки двома способами і шукаємо по них.

Fixed-size ріже текст по N слів з перекриттям, тупо і швидко, але може розрубати
речення посередині. Semantic збирає цілі речення поки не впреться в ліміт слів,
речення лишаються цілими, зате чанки виходять різного розміру.

Обидва набори чанків летять у свої окремі індекси, щоб пошук по них можна було
порівняти чесно, на одних і тих самих запитах.
"""

import os
import re
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

from common import MODEL_NAME, PARQUET_FILE, POOLING, VECTOR_DIM, load_model, wait_for_count

load_dotenv()

N_PAPERS = 30           # скільки найдовших статей беремо
FIXED_WORDS = 60        # розмір чанка для fixed-size
FIXED_OVERLAP = 15      # перекриття в словах
SEMANTIC_MAX_WORDS = 60  # мʼяка верхня межа для semantic, ціле речення понад неї не ріжемо
SEMANTIC_HARD_WORDS = 120  # а от речення довше за це вже розбиваємо силою, щоб не було монстрів
BATCH_SIZE = 100
METRIC = "cosine"
CLOUD, REGION = "aws", "us-east-1"

INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"

# Запити підібрані під зміст саме цих 30 статей, а вони переважно про алгоритми
# і структури даних. Загальні запити типу "training a neural network" тут ловити
# просто нічого, і порівняння двох стратегій вийшло б ні про що.
TEST_QUERIES = [
    "bloom filter for approximate membership queries",
    "reinforcement learning with recursive least squares",
    "approximation algorithm with provable guarantees for an NP-hard problem",
]

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = load_model()
df = pd.read_parquet(PARQUET_FILE)


def chunk_fixed(text: str, size: int = FIXED_WORDS, overlap: int = FIXED_OVERLAP) -> list[str]:
    """Ріжемо по словах вікном size з кроком size-overlap."""
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def chunk_semantic(text: str, max_words: int = SEMANTIC_MAX_WORDS,
                   hard_words: int = SEMANTIC_HARD_WORDS) -> list[str]:
    """
    Ліпимо речення одне до одного поки не набереться max_words. Це мʼяка межа,
    одне довге речення лишаємо цілим навіть якщо воно трохи більше за max_words,
    в цьому і сенс semantic, зберегти думку. Але якщо речення зовсім монстр,
    довше за hard_words, ріжемо його по словах, інакше на патологічному тексті
    вийшов би чанк на пів статті, який ще й не влізе у вікно моделі.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    chunks, current, count = [], [], 0
    for sentence in sentences:
        n = len(sentence.split())
        if n > hard_words:
            # спершу закриваємо те, що вже назбирали
            if current:
                chunks.append(" ".join(current))
                current, count = [], 0
            # довжелезне речення ріжемо силою на шматки по max_words слів
            words = sentence.split()
            for start in range(0, len(words), max_words):
                chunks.append(" ".join(words[start:start + max_words]))
            continue
        if current and count + n > max_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def ends_mid_sentence(chunk: str) -> bool:
    return not chunk.rstrip().endswith((".", "!", "?"))


def ensure_fresh_index(name: str) -> None:
    """
    Зносимо старий індекс чанків і робимо новий. Тут це критично, бо id чанків
    залежать від набору 30 найдовших статей. Якщо просто дозалити поверх, старі
    чанки, яких у новому наборі вже немає, лишаться в індексі і засмітять пошук.
    """
    if name in [ix["name"] for ix in pc.list_indexes()]:
        pc.delete_index(name)
        while name in [ix["name"] for ix in pc.list_indexes()]:
            time.sleep(1)
    print(f"Створюю індекс {name}")
    pc.create_index(name=name, dimension=VECTOR_DIM, metric=METRIC,
                    spec=ServerlessSpec(cloud=CLOUD, region=REGION))
    while not pc.describe_index(name).status["ready"]:
        time.sleep(1)


def upload(name: str, rows: list[dict]) -> None:
    """Кодуємо тексти чанків і заливаємо батчами."""
    ensure_fresh_index(name)
    index = pc.Index(name)
    texts = [r["text"] for r in rows]
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True)
    for start in tqdm(range(0, len(rows), BATCH_SIZE), desc=f"Upsert {name}"):
        batch = []
        for i in range(start, min(start + BATCH_SIZE, len(rows))):
            r = rows[i]
            batch.append({
                "id": r["id"],
                "values": vectors[i].tolist(),
                "metadata": {
                    "arxiv_id": r["arxiv_id"],
                    "title": r["title"],
                    "text": r["text"][:900],
                    "chunk_no": r["chunk_no"],
                    "year": r["year"],
                    "category": r["category"],
                },
            })
        index.upsert(vectors=batch)
    # чекаємо консистентності, інакше наступний же пошук по свіжому індексу
    # може вернути неповну або непосортовану видачу
    count = wait_for_count(index, len(rows))
    print(f"   у {name} тепер {count} векторів")


def safe_id(arxiv_id: str) -> str:
    """id вектора в Pinecone має бути ASCII, тому в arxiv_id типу cs/0501001 чистимо все зайве."""
    return re.sub(r"[^0-9A-Za-z]", "_", arxiv_id)


def build_rows(strategy: str, splitter) -> list[dict]:
    rows = []
    for _, paper in longest.iterrows():
        for n, text in enumerate(splitter(paper["abstract"])):
            rows.append({
                # id від arxiv_id, а не від позиції в топ-30. Позиційний id (p0_, p1_)
                # прилипав би до різних статей при зміні вибірки, це і був баг
                "id": f"{safe_id(paper['id'])}_{strategy}_{n}",
                "arxiv_id": paper["id"],
                "title": paper["title"],
                "text": text,
                "chunk_no": n,
                "year": int(paper["year"]),
                "category": paper["category"],
            })
    return rows


def search_chunks(name: str, query: str, top_k: int = 5):
    vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    res = pc.Index(name).query(vector=vec.tolist(), top_k=top_k, include_metadata=True)
    # сортуємо самі, на свіжому індексі Pinecone інколи вертає не строго за скором
    return sorted(res["matches"], key=lambda m: -m["score"])


# --- беремо 30 найдовших анотацій -------------------------------------------
df = df.assign(n_words=df["abstract"].str.split().str.len())
longest = df.nlargest(N_PAPERS, "n_words").reset_index(drop=True)

print(f"Модель {MODEL_NAME}, пулінг {POOLING}")
print(f"Взяв {N_PAPERS} найдовших статей, від {longest['n_words'].min()} "
      f"до {longest['n_words'].max()} слів в анотації")

fixed_rows = build_rows("fixed", chunk_fixed)
semantic_rows = build_rows("semantic", chunk_semantic)

for name, rows in (("fixed", fixed_rows), ("semantic", semantic_rows)):
    lengths = [len(r["text"].split()) for r in rows]
    broken = sum(ends_mid_sentence(r["text"]) for r in rows)
    print(f"\n{name}")
    print(f"   чанків {len(rows)}, слів у чанку від {min(lengths)} до {max(lengths)}, "
          f"в середньому {np.mean(lengths):.1f}")
    print(f"   чанків що обриваються посеред речення {broken} "
          f"({100 * broken / len(rows):.0f}%)")

# --- як overlap впливає на кількість чанків ---------------------------------
print("\nВплив overlap на кількість чанків при розмірі 60 слів")
for ov in (0, 10, 15, 20, 30, 45):
    total = sum(len(chunk_fixed(p, FIXED_WORDS, ov)) for p in longest["abstract"])
    # overlap/size це частка вікна, спільна з сусіднім чанком. Реальний приріст
    # збереженого тексту трохи інший, overlap/(size-overlap), але для інтуїції годиться
    print(f"   overlap {ov:>2} слів  ->  {total:>4} чанків, "
          f"перекриття вікна {100 * ov / FIXED_WORDS:.0f}%")

# --- заливаємо в Pinecone ---------------------------------------------------
print()
upload(INDEX_FIXED, fixed_rows)
upload(INDEX_SEMANTIC, semantic_rows)

# --- шукаємо по чанках ------------------------------------------------------
for query in TEST_QUERIES:
    print("\n" + "=" * 78)
    print(f"запит: {query}")
    print("=" * 78)
    for name in (INDEX_FIXED, INDEX_SEMANTIC):
        print(f"\n--- {name} ---")
        for rank, m in enumerate(search_chunks(name, query), 1):
            meta = m["metadata"]
            print(f"{rank}. [{m['score']:.4f}] чанк #{int(meta['chunk_no'])} з "
                  f"'{meta['title'][:55]}'")
            print(f"   {meta['text'][:170]}...")
