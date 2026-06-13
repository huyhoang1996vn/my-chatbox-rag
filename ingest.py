import os
import re
import httpx
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

COLLECTION_NAME = "sharecv_tos"
EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150


def _genai_client():
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


def fetch_tos(url: str) -> str:
    response = httpx.get(url, timeout=30, follow_redirects=True)
    response.raise_for_status()
    html = response.text
    html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL)
    html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL)
    html = re.sub(r'<[^>]+>', ' ', html)
    return re.sub(r'\s+', ' ', html).strip()


def get_chroma_client(path: str) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=path)


def collection_exists(chroma_path: str) -> bool:
    try:
        client = get_chroma_client(chroma_path)
        # An empty collection means a previous ingest crashed mid-run.
        return client.get_collection(COLLECTION_NAME).count() > 0
    except Exception:
        return False


def ingest(urls, chroma_path: str) -> int:
    if isinstance(urls, str):
        urls = [urls]

    ai_client = _genai_client()
    chroma_client = get_chroma_client(chroma_path)

    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    total = 0
    for url in urls:
        text = fetch_tos(url)
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            resp = ai_client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=chunk,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
            )
            collection.add(
                ids=[f"{url}::chunk_{i}"],
                embeddings=[resp.embeddings[0].values],
                documents=[chunk],
                metadatas=[{"source": url}],
            )
        total += len(chunks)

    return total
