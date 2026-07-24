"""
Крок 1. Читаємо сирий JSONL-дамп arXiv, чистимо і зберігаємо підмножину в parquet.

Чому не "перші 10 000 рядків", як у базовому варіанті методички.
Дамп відсортований за arXiv ID, тому перші 10 000 записів це тільки 2007 рік.
Я перевірив, там 10000 з 10000 статей за 2007, з них аж 10 штук cs.LG і 4 cs.CL.
На такому корпусі не працює ні фільтр "cs.LG за останні 5 років" з частини 3,
ні запити "BERT fine-tuning" та "Yann LeCun convolutional networks" з частини 5,
бо цих робіт у 2007 просто не існувало.

Тому за замовчуванням тут стратифікована вибірка.
Робимо один повний прохід по файлу, лишаємо статті у яких основна категорія
це CS або ML (cs.*, stat.ML), а всередині кожного року беремо reservoir sampling
з фіксованим seed, щоб вибірка була рівномірна за роками і відтворювана.

Режим "head" (як у методичці) лишив поруч, щоб можна було порівняти.
"""

import json
import os
import random
import re
import sys
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

# --- Налаштування ----------------------------------------------------------
INPUT_FILE = "data/arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000

SAMPLING = "stratified"        # "stratified" або "head" як у методичці
MIN_YEAR = 2007                # дамп починається з квітня 2007
CATEGORY_PREFIXES = ("cs.", "stat.ML")   # основна категорія статті
RANDOM_SEED = 100

os.makedirs("data", exist_ok=True)


def resolve_input_file() -> str:
    """Шлях можна ще передати першим аргументом, якщо дамп лежить деінде."""
    path = sys.argv[1] if len(sys.argv) > 1 else INPUT_FILE
    if not os.path.exists(path):
        raise SystemExit(
            f"Не знайшов {path}\n"
            "Треба завантажити датасет (kaggle datasets download -d Cornell-University/arxiv)\n"
            "і покласти arxiv-metadata-oai-snapshot.json у папку data/"
        )
    return path


def clean_text(text: str) -> str:
    """У сирих даних заголовки і анотації містять справжні переноси рядків
    та подвійні пробіли, тому згортаємо будь-які пробіли в один."""
    return re.sub(r"\s+", " ", text).strip()


def extract_year(paper: dict) -> int:
    """
    Беремо рік з першої версії статті, це і є дата публікації на arXiv.
    update_date це дата останнього оновлення, вона буває на роки пізніше.
    Формат created такий "Mon, 2 Apr 2007 19:18:42 GMT", рік стоїть четвертим.
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            return int(versions[0]["created"].split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    # запасний варіант, update_date у форматі YYYY-MM-DD
    try:
        return int(paper.get("update_date", "2000-01-01")[:4])
    except ValueError:
        return 0


def format_authors(paper: dict) -> str:
    """
    authors_parsed це структурований список [["Прізвище", "Ініціали", ""]].
    Збираємо з нього читабельний рядок "Прізвище І., Прізвище І.".
    Якщо його немає, беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        # тягнемо всіх авторів, а не перші 10. Інакше BM25 у скрипті 06 не знайде
        # автора, який стоїть далі десятого місця, а це рівно те, що ми обіцяємо
        # в пошуку по імені. Обрізання до 200 символів робиться пізніше і тільки
        # для метаданих Pinecone (крок 03), у parquet лишається повний список.
        for entry in parsed:
            last = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        if parts:
            return ", ".join(parts)
    return clean_text(paper.get("authors", ""))


def build_record(paper: dict) -> dict | None:
    """Перевірка і приведення одного сирого запису до потрібних полів."""
    abstract = clean_text(paper.get("abstract", ""))
    title = clean_text(paper.get("title", ""))
    # записи без анотації або заголовка пропускаємо
    if not abstract or not title:
        return None

    # categories може містити кілька категорій через пробіл, типу "cs.LG cs.AI"
    # першу вважаємо основною
    categories_raw = paper.get("categories") or "unknown"
    primary_category = categories_raw.split()[0]

    return {
        "id": paper["id"],
        "title": title,
        "abstract": abstract,
        "authors": format_authors(paper),
        "year": extract_year(paper),
        "category": primary_category,
    }


def collect_head(path: str) -> list[dict]:
    """Базовий варіант з методички, перші MAX_RECORDS придатних записів."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Читаємо датасет (head)", unit=" рядків"):
            if len(records) >= MAX_RECORDS:
                break
            line = line.strip()
            if not line:
                continue
            record = build_record(json.loads(line))
            if record:
                records.append(record)
    return records


def collect_stratified(path: str) -> list[dict]:
    """
    Один повний прохід по файлу з reservoir sampling у розрізі років.
    Reservoir тут тому, що наперед невідомо скільки статей у кожному році,
    а тримати в пам'яті всі 2.7 млн записів то собі дорожче.
    """
    random.seed(RANDOM_SEED)

    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    # дешевий префільтр по сирому рядку. категорії йдуть одразу після "categories":"
    # і першою стоїть основна. вмикаємо тільки якщо формат дампу компактний
    use_prefilter = '"categories":"' in first_line
    prefixes = tuple(f'"categories":"{p}' for p in CATEGORY_PREFIXES)
    if not use_prefilter:
        print("! формат JSON не такий як очікувалось, префільтр вимкнув, буде повільніше")

    reservoirs: dict[int, list[dict]] = defaultdict(list)   # рік -> вибірка
    seen_per_year: dict[int, int] = defaultdict(int)        # рік -> скільки всього бачили
    n_years_expected = 20                                   # 2007..2026, уточниться нижче
    capacity = max(1, (MAX_RECORDS * 2) // n_years_expected)  # запас на бідні роки

    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Читаємо датасет (stratified)", unit=" рядків"):
            if use_prefilter and not any(p in line for p in prefixes):
                continue
            line = line.strip()
            if not line:
                continue

            paper = json.loads(line)
            primary = (paper.get("categories") or "").split()
            if not primary or not primary[0].startswith(CATEGORY_PREFIXES):
                continue

            record = build_record(paper)
            if not record or record["year"] < MIN_YEAR:
                continue

            year = record["year"]
            seen_per_year[year] += 1
            bucket = reservoirs[year]
            if len(bucket) < capacity:
                bucket.append(record)
            else:
                # звичайний reservoir sampling, міняємо випадковий елемент
                j = random.randrange(seen_per_year[year])
                if j < capacity:
                    bucket[j] = record

    print("\nСкільки статей CS/ML знайшлось у дампі по роках")
    for year in sorted(seen_per_year):
        print(f"  {year}  {seen_per_year[year]:>7}")

    # рівна квота на рік, а залишок добираємо по колу, якщо якийсь рік бідний
    years = sorted(reservoirs)
    quota = max(1, MAX_RECORDS // len(years))
    selected, leftovers = [], []
    for year in years:
        bucket = reservoirs[year]
        random.shuffle(bucket)
        selected.extend(bucket[:quota])
        leftovers.extend(bucket[quota:])
    random.shuffle(leftovers)
    selected.extend(leftovers[: max(0, MAX_RECORDS - len(selected))])
    return selected[:MAX_RECORDS]


input_file = resolve_input_file()
print(f"Джерело {input_file}")
print(f"Режим вибірки {SAMPLING}"
      + (f", категорії {', '.join(CATEGORY_PREFIXES)}*" if SAMPLING == "stratified" else ""))

records = collect_head(input_file) if SAMPLING == "head" else collect_stratified(input_file)

df = pd.DataFrame(records).sort_values(["year", "id"]).reset_index(drop=True)

print(f"\nЗавантажено статей {len(df)}")
print(f"\nРозподіл за категоріями, топ-10")
print(df["category"].value_counts().head(10))
print(f"\nРозподіл за роками")
print(df["year"].value_counts().sort_index())
print(f"\nДовжина анотацій у словах, "
      f"медіана {int(df['abstract'].str.split().str.len().median())}, "
      f"максимум {int(df['abstract'].str.split().str.len().max())}")
print(f"\nПриклад запису")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f"\nЗбережено в {OUTPUT_FILE}")
