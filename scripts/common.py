"""
Спільні речі для всіх скриптів, щоб не копіювати одне й те саме по файлах.

Найважливіше тут це load_model(). Модель обов'язково має збиратись однаково
в усіх скриптах, бо якщо документи закодувати одним пулінгом, а запит іншим,
вектори опиняться фактично в різних просторах і пошук перетвориться на кашу.
"""

import os
import time

from sentence_transformers import SentenceTransformer, models

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
MAX_SEQ_LENGTH = 512

# specter2 навчався на CLS-токені, а SentenceTransformer за замовчуванням
# чіпляє mean pooling, бо в репозиторії моделі немає конфіга sentence-transformers.
# Різницю я заміряв окремо (див. README), CLS помітно кращий, тому він дефолтом.
POOLING = os.environ.get("SPECTER_POOLING", "cls")

PARQUET_FILE = "data/arxiv_subset.parquet"
EMBEDDINGS_FILE = "embeddings/embeddings.npy"
IDS_FILE = "embeddings/ids.npy"
INDEX_NAME = "arxiv-papers"


def load_model(pooling: str = POOLING) -> SentenceTransformer:
    """Збираємо specter2 з потрібним пулінгом."""
    if pooling == "mean":
        # так робить методичка, SentenceTransformer(MODEL_NAME) дає саме це
        model = SentenceTransformer(MODEL_NAME)
        model.max_seq_length = MAX_SEQ_LENGTH
        return model

    transformer = models.Transformer(MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH)
    # у свіжих версіях sentence-transformers метод перейменували, тому обидва варіанти
    get_dim = getattr(transformer, "get_embedding_dimension", None) or transformer.get_word_embedding_dimension
    pooler = models.Pooling(get_dim(), pooling_mode="cls")
    return SentenceTransformer(modules=[transformer, pooler])


def make_text(title: str, abstract: str) -> str:
    """Формат входу для specter2, заголовок і анотація через [SEP]."""
    return f"{title} [SEP] {abstract}"


def wait_for_count(index, expected: int, timeout: float = 90.0, poll: float = 2.0) -> int:
    """
    Чекаємо поки в індексі стане рівно expected векторів.
    Pinecone serverless консистентний не миттєво, тому просто sleep це рулетка,
    після нього запит може влучити в напівзалитий або ще не побудований індекс.
    Тут крутимось у циклі поки лічильник не зійдеться або не вийде час.
    """
    deadline = time.time() + timeout
    count = 0
    while time.time() < deadline:
        count = index.describe_index_stats().get("total_vector_count", 0)
        if count >= expected:
            return count
        time.sleep(poll)
    return count
