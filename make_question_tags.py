import os
import ast
import json
import re
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI

# ── Настройки ────────────────────────────────────────────────────────────────
TRAIN_PATH = "train_data.csv"     # источник уникальных тегов
TRAIN_TAG_COLUMN = "tags"         # столбец с тегами в train_data.csv
QUESTIONS_PATH = "questions.csv"  # входные вопросы со столбцом "Вопрос"
OUT_PATH = "questions_with_tags_keywords.csv"
MODEL = "openrouter/mistralai/mistral-small-3.2-24b-instruct"
TEMPERATURE = 0.2

# ── Подключение API ─────────────────────────────────────────────────────────
load_dotenv()
client = OpenAI(
    base_url="https://ai-for-finance-hack.up.railway.app/",
    api_key=os.getenv("LLM_API_KEY"),
)

# ── Утилиты ─────────────────────────────────────────────────────────────────
def _safe_parse_tag_field(cell: str):
    if pd.isna(cell):
        return []
    s = str(cell).strip()
    try:
        if s.startswith("[") and s.endswith("]"):
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed]
    except Exception:
        pass
    return [t.strip() for t in s.split(",") if t.strip()]

def extract_unique_tags(train_path=TRAIN_PATH, tag_column=TRAIN_TAG_COLUMN):
    df = pd.read_csv(train_path)
    all_tags = set()
    if tag_column not in df.columns:
        raise ValueError(f"В {train_path} нет столбца '{tag_column}'")
    for cell in df[tag_column].dropna():
        for t in _safe_parse_tag_field(cell):
            if t:
                all_tags.add(t.lower())
    return sorted(all_tags)

def parse_llm_json_field(raw_text: str, key: str):
    if not raw_text:
        return []
    match = re.search(r"\{.*\}", raw_text, flags=re.S)
    candidate = match.group(0) if match else raw_text
    candidate = candidate.strip().strip("`")
    try:
        data = json.loads(candidate)
        if isinstance(data, dict) and key in data and isinstance(data[key], list):
            return [str(t).strip() for t in data[key] if str(t).strip()]
    except Exception:
        pass
    inner = re.search(rf'"{key}"\s*:\s*\[(.*?)\]', candidate, flags=re.S)
    if inner:
        return [m.strip() for m in re.findall(r'"(.*?)"', inner.group(1)) if m.strip()]
    return []

def choose_tags_and_keywords(question: str, allowed_tags: list[str]):
    tag_list = ", ".join(allowed_tags)
    prompt = f"""
Ты — финансовый аналитик и классификатор вопросов.
1️⃣ Выбери от 1 до 5 наиболее подходящих ТЕГОВ из списка (не придумывай новых).
2️⃣ Определи 3–7 КЛЮЧЕВЫХ СЛОВ (важных терминов, имён собственных, сущностей из вопроса).

ДОСТУПНЫЕ ТЕГИ:
{tag_list}

ВОПРОС:
\"\"\"{question}\"\"\"

Формат вывода строго JSON:
{{
  "tags": ["тег1", "тег2"],
  "keywords": ["слово1", "слово2", "слово3"]
}}
"""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
    )
    text = resp.choices[0].message.content
    tags = parse_llm_json_field(text, "tags")
    keywords = parse_llm_json_field(text, "keywords")

    # фильтруем теги — только разрешённые
    allowed = set(t.lower() for t in allowed_tags)
    clean_tags = []
    for t in tags:
        tl = t.lower().strip()
        if tl in allowed and tl not in (x.lower() for x in clean_tags):
            clean_tags.append(t)
    return clean_tags, keywords

# ── Основной запуск ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🔍 Извлекаем уникальные теги из train_data.csv ...")
    unique_tags = extract_unique_tags()
    if not unique_tags:
        raise RuntimeError("Не удалось получить ни одного тега из train_data.csv")
    print(f"Найдено уникальных тегов: {len(unique_tags)}")

    questions_df = pd.read_csv(QUESTIONS_PATH)
    if "Вопрос" not in questions_df.columns:
        raise ValueError(f"В {QUESTIONS_PATH} нет столбца 'Вопрос'")

    all_tags, all_keywords = [], []
    for q in tqdm(questions_df["Вопрос"], desc="Теги и ключевые слова"):
        try:
            tags, keywords = choose_tags_and_keywords(q, unique_tags)
            all_tags.append(", ".join(tags))
            all_keywords.append(", ".join(keywords))
        except Exception as e:
            all_tags.append(f"[error: {e}]")
            all_keywords.append(f"[error: {e}]")

    out_df = pd.DataFrame({
        "Вопрос": questions_df["Вопрос"],
        "Теги": all_tags,
        "Ключевые слова": all_keywords
    })
    out_df.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"✅ Готово! Сохранено в {OUT_PATH}")
