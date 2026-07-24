"""
Крок 2. Кодуємо статті моделлю specter2 і складаємо вектори в npy.

Текст для кожної статті збираємо як title + " [SEP] " + abstract, бо саме на
такому форматі specter навчався, роздільник тут не для краси.

Вектори нормалізуємо одразу (normalize_embeddings=True), тоді косинус дорівнює
скалярному добутку і в Pinecone можна спокійно брати метрику dotproduct.
"""

import os

import numpy as np
import pandas as pd

from common import (EMBEDDINGS_FILE, IDS_FILE, MAX_SEQ_LENGTH, MODEL_NAME,
                    PARQUET_FILE, POOLING, load_model, make_text)

BATCH_SIZE = 64

os.makedirs("embeddings", exist_ok=True)

df = pd.read_parquet(PARQUET_FILE)
texts = [make_text(t, a) for t, a in zip(df["title"], df["abstract"])]

print(f"Модель {MODEL_NAME}, пулінг {POOLING}")
model = load_model()
print(f"Пристрій {model.device}, max_seq_length {model.max_seq_length}")

# скільки текстів довші за вікно моделі і будуть мовчки обрізані.
# рахуємо в токенах, а не в словах, бо у наукових текстах з формулами і назвами
# один запис на 348 слів легко дає під 800 токенів
tok_lens = [len(ids) for ids in model.tokenizer([t for t in texts], truncation=False)["input_ids"]]
over = sum(1 for n in tok_lens if n > MAX_SEQ_LENGTH)
print(f"Токенів на запис, медіана {int(np.median(tok_lens))}, максимум {max(tok_lens)}")
print(f"Записів довших за {MAX_SEQ_LENGTH} токенів (обрізаються) {over} ({100 * over / len(texts):.1f}%)")

embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)

print(f"\nОброблено текстів {len(embeddings)}")
print(f"Розмірність ембеддингів {embeddings.shape[1]}")
print(f"Норма першого ембеддинга {np.linalg.norm(embeddings[0]):.6f}")
print(f"Тип даних {embeddings.dtype}, розмір у пам'яті {embeddings.nbytes / 1024 / 1024:.1f} MB")

np.save(EMBEDDINGS_FILE, embeddings)
# порядок рядків parquet і векторів мусить збігатись, тому поруч кладемо id статей.
# крок 03 звірить цей список з parquet і не дасть приліпити чужі вектори до метаданих
np.save(IDS_FILE, df["id"].to_numpy())
print(f"\nЗбережено вектори в {EMBEDDINGS_FILE}, id статей в {IDS_FILE}")
