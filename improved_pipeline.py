import pandas as pd
import numpy as np
import faiss
import pickle
import requests
from tqdm import tqdm
from openai import OpenAI
# from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

# ==============================
# 1. Настройка окружения
# ==============================
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["FAISS_NUM_THREADS"] = "1"

load_dotenv()
LLM_API_KEY = os.getenv("LLM_API_KEY")
EMBEDDER_API_KEY = os.getenv("EMBEDDER_API_KEY")
BASE_URL = "https://ai-for-finance-hack.up.railway.app/"
LLM_MODEL = "openrouter/mistralai/mistral-small-3.2-24b-instruct"
EMBED_MODEL = "text-embedding-3-small"  # индекс построен по этой модели
RERANK_MODEL = "deepinfra/Qwen/Qwen3-Reranker-4B"

client = OpenAI(api_key=LLM_API_KEY, base_url=BASE_URL)

# ==============================
# 2. Загрузка FAISS-индекса
# ==============================
print("Загружаем FAISS индекс...")
index = faiss.read_index("faiss.index")
with open("faiss_meta.pkl", "rb") as f:
    meta = pickle.load(f)


# ==============================
# 3. Функции поиска и реранка
# ==============================
def rerank_docs(query, documents, key):
    """Вызывает онлайн-реранкер через API /rerank"""
    url = f"{BASE_URL}/rerank"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}"
    }
    payload = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": documents
    }
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()
    return response.json()


def search_faiss_online_rerank(query, k_faiss=20, k_final=5):
    """Комбинированный поиск: FAISS + онлайн-реранкер"""
    # 1️⃣ FAISS поиск
    client_embed = OpenAI(api_key=EMBEDDER_API_KEY, base_url=BASE_URL)
    q_emb = client_embed.embeddings.create(model=EMBED_MODEL, input=[query]).data[0].embedding
    q_emb = np.array(q_emb, dtype=np.float32).reshape(1, -1)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k_faiss)

    candidates = []
    for idx, score in zip(I[0], D[0]):
        doc = meta[idx]
        doc["_faiss_score"] = float(score)
        candidates.append(doc)

    # 2️⃣ Подготавливаем тексты для реранкера
    docs_for_rerank = [f"{c['title']}\n{c['text']}" for c in candidates]

    # 3️⃣ Реранкер
    try:
        rerank_response = rerank_docs(query, docs_for_rerank, key=EMBEDDER_API_KEY)
        reranked = rerank_response.get("results", [])
    except Exception as e:
        print(f"⚠️ Ошибка при обращении к реранкеру: {e}")
        return candidates[:k_final]

    # 4️⃣ Соединяем результаты с метаданными
    scored_docs = []
    for r in reranked:
        idx = r.get("index")
        score = r.get("score", 0)
        if idx is not None and idx < len(candidates):
            doc = candidates[idx].copy()
            doc["_rerank_score"] = score
            scored_docs.append(doc)

    scored_docs = sorted(scored_docs, key=lambda x: x["_rerank_score"], reverse=True)
    return scored_docs[:k_final]


# ==============================
# 4. Формирование промпта
# ==============================
def build_prompt_with_meta(question, docs):
    """Формирует промпт для LLM с учётом тегов, аннотаций и контекста"""
    prompt = (
        "Ты — интеллектуальный помощник Райффайзенбанка.\n"
        "Твоя задача — ответить на вопрос пользователя, используя предоставленные документы.\n\n"
        "Используй только факты из контекста и отвечай профессионально.\n\n"

        "Контекст:\n"
    )
    for i, doc in enumerate(docs, 1):
        prompt += f"=== Документ {i} ===\n"
        # prompt += f"ID: {doc.get('id', 'N/A')}\n"
        prompt += f"Аннотация: {doc.get('annotation', 'нет')}\n"
        prompt += f"Теги: {doc.get('tags', 'нет')}\n"
        prompt += f"Заголовок: {doc.get('title', 'нет')}\n"
        prompt += f"Текст:\n{doc.get('text', '')}\n\n"

    prompt += f"Вопрос клиента:\n{question}\n\n"
    prompt += f"""Инструкции:
    1. Не выдумывай новых фактов и не добавляй предположений.
    2. Формулируй ответ простым и понятным языком, в 2–4 предложениях.
    3. Не повторяй вопрос и не упоминай слово “контекст”.
    4. Если в контексте описаны разные ситуации, выбери наиболее релевантную.\n"""
    return prompt.strip()


# ==============================
# 5. Генерация ответа
# ==============================
def generate_answer(question):
    """Находит контекст, формирует промпт и вызывает LLM"""
    enriched_query = f"Вопрос по финансам и банкингу: {question}"
    docs = search_faiss_online_rerank(enriched_query, k_faiss=20, k_final=5)
    prompt = build_prompt_with_meta(question, docs)

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


# ==============================
# 6. Основной запуск
# ==============================
if __name__ == "__main__":
    print("Начинаем генерацию ответов...")
    questions_df = pd.read_csv("questions.csv")
    answers = []

    for q in tqdm(questions_df["Вопрос"], desc="Обработка вопросов"):
        try:
            ans = generate_answer(q)
        except Exception as e:
            ans = f"[Ошибка генерации: {e}]"
        answers.append(ans)

    questions_df["Ответы на вопрос"] = answers
    questions_df.to_csv("submission.csv", index=False, encoding="utf-8")
    print("✅ Готово! Результаты сохранены в submission.csv")
