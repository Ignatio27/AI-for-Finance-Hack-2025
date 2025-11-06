import pandas as pd
import numpy as np
import faiss
import pickle
import re
import ast
import requests
from tqdm import tqdm
from openai import OpenAI


# ==========================
# 🔧 Настройки
# ==========================
EMBEDDER_API_KEY = "sk-flmwObPsSp1h_7HPE19QIw"
BASE_URL = "https://ai-for-finance-hack.up.railway.app/"
MODEL_NAME = "text-embedding-3-small"


# ==========================
# 📄 Подготовка текста
# ==========================
def split_markdown(md_text, max_chars=750, overlap=150):
    """Разделяет markdown по заголовкам и длине"""
    blocks = re.split(r'(?m)^(\#{1,6}\s.+)$', md_text)
    sections = []
    for i in range(1, len(blocks), 2):
        title = blocks[i].strip()
        body = blocks[i + 1] if i + 1 < len(blocks) else ""
        text = f"{title}\n{body}".strip()
        for start in range(0, len(text), max_chars - overlap):
            chunk = text[start:start + max_chars]
            sections.append({"title": title, "text": chunk})
    if not sections:
        sections = [{"title": "NO_TITLE", "text": md_text[:max_chars]}]
    return sections


def build_rich_text(annotation, tags, text):
    """Объединяет аннотацию, теги и текст в один блок"""
    try:
        tags_list = ast.literal_eval(tags) if isinstance(tags, str) and tags.startswith("[") else [tags]
    except Exception:
        tags_list = [tags]
    tags_str = ", ".join(map(str, tags_list))
    return (
        f"Document context:\n"
        f"Annotation: {annotation}\n"
        f"Tags: {tags_str}\n"
        f"Content:\n{text}"
    )


# ==========================
# 🔢 Эмбеддинги и FAISS
# ==========================
def embed_texts_online(texts, model=MODEL_NAME, batch_size=100):
    """Генерация эмбеддингов через OpenAI API"""
    client = OpenAI(api_key=EMBEDDER_API_KEY, base_url=BASE_URL)
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Эмбеддинги"):
        batch = texts[i:i+batch_size]
        response = client.embeddings.create(model=model, input=batch)
        batch_embeddings = [np.array(e.embedding, dtype=np.float32) for e in response.data]
        embeddings.extend(batch_embeddings)
    return np.vstack(embeddings)


def build_faiss_index(embeddings, meta, index_path="faiss.index", meta_path="faiss_meta.pkl"):
    """Создает FAISS индекс и сохраняет метаданные"""
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"✅ FAISS индекс сохранён: {index_path}")
    print(f"✅ Метаданные сохранены: {meta_path}")


# ==========================
# 🔍 Поиск + Reranker
# ==========================
def rerank_docs(query, documents, key):
    """Вызывает онлайн-реранкер через API /rerank"""
    url = "https://ai-for-finance-hack.up.railway.app/rerank"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}"
    }
    payload = {
        "model": "deepinfra/Qwen/Qwen3-Reranker-4B",
        "query": query,
        "documents": documents
    }
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()
    return response.json()


def search_faiss_online_rerank(query, k_faiss=20, k_final=5):
    """
    Сначала FAISS (approximate nearest neighbors),
    затем reranker через /rerank endpoint.
    Возвращает top_k_final документов по смысловой релевантности.
    """
    # 1️⃣ FAISS-поиск
    index = faiss.read_index("faiss.index")
    with open("faiss_meta.pkl", "rb") as f:
        meta = pickle.load(f)

    client = OpenAI(api_key=EMBEDDER_API_KEY, base_url=BASE_URL)
    q_emb = client.embeddings.create(model=MODEL_NAME, input=[query]).data[0].embedding
    q_emb = np.array(q_emb, dtype=np.float32).reshape(1, -1)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k_faiss)

    candidates = []
    for idx, score in zip(I[0], D[0]):
        doc = meta[idx]
        doc["_faiss_score"] = float(score)
        candidates.append(doc)

    # 2️⃣ Подготовка данных для реранкера
    docs_for_rerank = [f"{c['title']}\n{c['text']}" for c in candidates]

    # 3️⃣ Вызов реранкера
    try:
        rerank_response = rerank_docs(query, docs_for_rerank, key=EMBEDDER_API_KEY)
        reranked = rerank_response.get("results", [])
    except Exception as e:
        print(f"⚠️ Ошибка при обращении к реранкеру: {e}")
        return candidates[:k_final]

    # 4️⃣ Объединение с метаданными
    scored_docs = []
    for r in reranked:
        idx = r.get("index")
        score = r.get("score", 0)
        if idx is not None and idx < len(candidates):
            doc = candidates[idx].copy()
            doc["_rerank_score"] = score
            scored_docs.append(doc)

    # 5️⃣ Сортировка
    scored_docs = sorted(scored_docs, key=lambda x: x["_rerank_score"], reverse=True)
    return scored_docs[:k_final]


# ==========================
# 🚀 Основной запуск
# ==========================
def main():
    # === 1. Загружаем данные ===
    df = pd.read_csv("train_data.csv")

    all_chunks = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Подготовка чанков"):
        doc_id = row["id"]
        annotation = str(row["annotation"])
        tags = str(row["tags"])
        text = str(row["text"])
        rich_text = build_rich_text(annotation, tags, text)
        chunks = split_markdown(rich_text)
        for chunk in chunks:
            enriched_text = (
                # f"Annotation: {annotation}\n"
                f"Tags: {tags.replace("'", "")}\n"
                f"Content:\n{chunk['text']}"
            )
            all_chunks.append({
                "id": doc_id,
                "annotation": annotation,
                "tags": tags,
                "title": chunk["title"],
                "text": enriched_text
            })

    print(f"📄 Всего чанков: {len(all_chunks)}")
    print(f"Пример чанка:\n{all_chunks[20]['text'][:500]}...\n")

    # # === 2. Генерируем эмбеддинги и создаем индекс ===
    # texts = [c["text"] for c in all_chunks]
    # embeddings = embed_texts_online(texts)
    # build_faiss_index(embeddings, all_chunks)

    # # === 3. Пример поиска ===
    # query = "Как просрочка по «беспроцентному» займу скажется на переплате/ПСК?"
    # enriched_query = f"Вопрос по финансам и банкингу: {query}"

    # print(f"\n🔍 Запрос: {query}\n")
    # top_docs = search_faiss_online_rerank(enriched_query, k_faiss=20, k_final=5)

    # for doc in top_docs:
    #     print(f"ID: {doc['id']} | Заголовок: {doc['title']}")
    #     print(f"FAISS score: {doc.get('_faiss_score', 0):.4f} | Rerank score: {doc.get('_rerank_score', 0):.4f}")
    #     print(doc['text'][:300].replace("\n", " ") + "...")
    #     print("-" * 100)


if __name__ == "__main__":
    main()
