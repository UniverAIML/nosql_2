"""
Крок 6. Гібридний пошук, BM25 плюс вектори, зшиті через Reciprocal Rank Fusion.

RRF бере не скори, а місця в списках, і додає 1/(k+rank) по всіх методах.
Через це не треба ніяк нормалізувати між собою скор BM25 (не обмежений зверху)
і косинус (від -1 до 1), що і робить фьюжн таким зручним.

Один момент по BM25. У методичці сказано індексувати заголовки і анотації,
але тоді запит з іменем автора шукати нема по чому, бо автори лежать в
окремому полі. Тому в документ BM25 я додав ще й рядок авторів, інакше
приклад з Yann LeCun просто не має шансу спрацювати.
"""

import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi

from common import INDEX_NAME, MODEL_NAME, PARQUET_FILE, POOLING, load_model

load_dotenv()

TOP_K = 10        # беремо ширше, щоб RRF було що переранжовувати
SHOW = 5          # а показуємо топ-5
RRF_K = 60        # класичне значення з статті про RRF
INCLUDE_AUTHORS = True

QUERIES = [
    ("точний термін", "BERT fine-tuning"),
    ("ім'я автора", "Yann LeCun convolutional networks"),
    ("перефразування", "making computers understand human emotions from text"),
]

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = load_model()
df = pd.read_parquet(PARQUET_FILE).reset_index(drop=True)


def tokenize(text: str) -> list[str]:
    # \w а не [a-z0-9], інакше акцентовані прізвища (Balázs) кришаться на шматки,
    # а кирилиця чи інша не-латиниця дає взагалі порожній список токенів
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


corpus = df["title"] + " " + df["abstract"]
if INCLUDE_AUTHORS:
    corpus = corpus + " " + df["authors"]
bm25 = BM25Okapi([tokenize(doc) for doc in corpus])


def search_bm25(query: str, top_k: int = TOP_K) -> list[int]:
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    order = np.argsort(-scores)[:top_k]
    # якщо жоден токен не збігся, скори усі нульові і argsort поверне випадкові
    # перші рядки. краще чесно віддати порожньо, ніж видавати сміття за результат
    return [int(i) for i in order if scores[i] > 0]


def search_vector(query: str, top_k: int = TOP_K) -> list[int]:
    vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    res = index.query(vector=vec.tolist(), top_k=top_k, include_metadata=False)
    matches = sorted(res["matches"], key=lambda m: -m["score"])
    # id має вигляд paper_<номер рядка в parquet>
    return [int(m["id"].split("_")[1]) for m in matches]


def rrf(ranked_lists: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """
    Класичний RRF, score(d) = сума 1/(k + rank) по всіх списках де є d.
    Увага з нічиїми, коли списки не перетинаються, лідери обох методів дають
    однаковий 1/(k+1). Тут перемагає той, чий список ми передали першим, бо
    сортування стабільне. Тобто на непересічних видачах "перше місце гібрида"
    це не рішення фьюжна, а просто порядок аргументів, у README це чесно сказано.
    """
    scores: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, 1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def show(idxs, scores=None, note: str = "") -> None:
    for rank, i in enumerate(idxs[:SHOW], 1):
        row = df.iloc[i]
        score = f"{scores[rank - 1]:.5f}  " if scores is not None else ""
        print(f"  {rank}. {score}[{row['category']}, {row['year']}] {row['title'][:70]}")
        print(f"      {row['authors'][:70]}")
    if note:
        print(f"  {note}")


print(f"Модель {MODEL_NAME}, пулінг {POOLING}, індекс {INDEX_NAME}")
print(f"BM25 побудований по {len(df)} документах"
      + (", у документ входять title, abstract і authors" if INCLUDE_AUTHORS else ""))

for kind, query in QUERIES:
    print("\n" + "=" * 78)
    print(f"ЗАПИТ ({kind}): {query}")
    print("=" * 78)

    bm_ids = search_bm25(query)
    vec_ids = search_vector(query)
    # RRF рахуємо рівно на тих самих списках, які показуємо. Раніше тут був окремий
    # search_hybrid, який шукав ще раз, і теоретично зливав у фьюжн інші списки
    hybrid = rrf([bm_ids, vec_ids])
    hyb_ids = [doc for doc, _ in hybrid]
    hyb_scores = [score for _, score in hybrid]

    print("\nBM25 топ-5")
    show(bm_ids)
    print("\nВекторний пошук топ-5")
    show(vec_ids)
    print("\nГібрид RRF топ-5")
    show(hyb_ids, hyb_scores)

    only_hybrid = [i for i in hyb_ids[:SHOW] if i not in set(bm_ids[:SHOW]) | set(vec_ids[:SHOW])]
    print(f"\n  у гібридному топ-5 нових статей (не було в топ-5 жодного методу) {len(only_hybrid)}")
    for i in only_hybrid:
        bm_rank = bm_ids.index(i) + 1 if i in bm_ids else "-"
        vec_rank = vec_ids.index(i) + 1 if i in vec_ids else "-"
        print(f"      {df['title'][i][:60]}  (BM25 місце {bm_rank}, вектор місце {vec_rank})")

    both = set(bm_ids[:SHOW]) & set(vec_ids[:SHOW])
    print(f"  спільних статей у топ-5 BM25 і вектора {len(both)}")

# --- як впливає параметр k --------------------------------------------------
print("\n" + "=" * 78)
print("ЯК k В RRF ВПЛИВАЄ НА ВИДАЧУ")
print("=" * 78)
for kind, query in QUERIES:
    bm_ids, vec_ids = search_bm25(query), search_vector(query)
    common = len(set(bm_ids) & set(vec_ids))
    print(f"\nзапит ({kind}): {query}")
    print(f"   статей, що є в обох списках топ-{TOP_K}: {common}")
    for k in (60, 10, 1):
        ranked = rrf([bm_ids, vec_ids], k=k)
        ids = [doc for doc, _ in ranked][:SHOW]
        titles = " | ".join(df["title"][i][:28] for i in ids)
        print(f"   k = {k:>2}  ->  {titles}")
