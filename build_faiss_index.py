import pandas as pd
import numpy as np
import faiss
import pickle
import re
import ast
from tqdm import tqdm
from openai import OpenAI
from sentence_transformers import SentenceTransformer

EMBEDDER_API_KEY = "наш API ключ"
BASE_URL = "https://ai-for-finance-hack.up.railway.app/"
MODEL_NAME = "text-embedding-3-large"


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
    # fallback: если заголовков нет вообще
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


def embed_texts_offline(texts, model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", batch_size=100):
    """Генерация эмбеддингов через локальную модель SentenceTransformer"""
    model = SentenceTransformer(model_name)
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Эмбеддинги"):
        batch = texts[i:i+batch_size]
        batch_embeddings = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        embeddings.append(batch_embeddings)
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
    print(f"FAISS индекс сохранён: {index_path}")
    print(f"Метаданные сохранены: {meta_path}")

def search_faiss_online(query, k=5): 
    index = faiss.read_index("faiss.index") 
    with open("faiss_meta.pkl", "rb") as f: meta = pickle.load(f) 
    client = OpenAI(api_key=EMBEDDER_API_KEY, base_url=BASE_URL) 
    q_emb = client.embeddings.create(model=MODEL_NAME, input=[query]).data[0].embedding 
    q_emb = np.array(q_emb, dtype=np.float32).reshape(1, -1) 
    faiss.normalize_L2(q_emb) 
    D, I = index.search(q_emb, k) 
    results = [] 
    for idx, score in zip(I[0], D[0]): 
        item = meta[idx] 
        item["_score"] = float(score) 
        results.append(item)
    return results

def search_faiss_offline(query, k=5):
    """Простой поиск в FAISS: кодируем запрос локально и ищем похожие тексты"""
    index = faiss.read_index("faiss.index")
    with open("faiss_meta.pkl", "rb") as f:
        meta = pickle.load(f)
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    query_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    faiss.normalize_L2(query_emb)
    D, I = index.search(query_emb, k)
    results = []
    for idx, score in zip(I[0], D[0]):
        item = meta[idx]
        item["_score"] = float(score)
        results.append(item)
    return results


if __name__ == "__main__":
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
            all_chunks.append({
                "id": doc_id,
                "annotation": annotation,
                "tags": tags,
                "title": chunk["title"],
                "text": chunk["text"]
            })

    print(f"Всего чанков: {len(all_chunks)}")

    texts = [c["text"] for c in all_chunks]
    embeddings = embed_texts_offline(texts)
    build_faiss_index(embeddings, all_chunks)
    
    query = "Как просрочка по «беспроцентному» займу скажется на переплате/ПСК?"

    res = search_faiss_offline(f"Вопрос по финансам и банкингу: {query}", k=3)
    unique = {}
    for r in res:
        if r["id"] not in unique:
            unique[r["id"]] = r
    top_docs = list(unique.values())[:3]
    print(top_docs)
