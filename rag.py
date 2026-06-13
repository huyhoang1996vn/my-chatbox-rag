import os
from typing import Generator
from google.genai import types
from dotenv import load_dotenv
from ingest import get_chroma_client, COLLECTION_NAME, EMBEDDING_MODEL, _genai_client

load_dotenv()

GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-2.5-flash")

SYSTEM_PROMPT = (
    "Bạn là trợ lý hỗ trợ Cộng Tác Viên (CTV) của ShareCV.vn. "
    "Chỉ trả lời dựa trên nội dung điều khoản được cung cấp bên dưới. "
    "Trả lời bằng tiếng Việt, ngắn gọn và chính xác. "
    "Nếu thông tin không có trong điều khoản, hãy nói: "
    "'Tôi sẽ xem lại điều khoản và trả lời bạn sau.'"
)

NO_CONTEXT_REPLY = "Tôi không tìm thấy thông tin liên quan trong điều khoản."


def build_prompt(query: str, chunks: list[str], history: list[dict]) -> list[dict]:
    context = "\n\n---\n\n".join(chunks)
    messages = []

    for turn in history:
        role = "model" if turn["role"] == "assistant" else "user"
        messages.append({"role": role, "parts": [{"text": turn["content"]}]})

    user_content = f"Điều khoản tham khảo:\n{context}\n\nCâu hỏi: {query}"
    messages.append({"role": "user", "parts": [{"text": user_content}]})

    return messages


def retrieve_chunks(query: str, chroma_path: str, top_k: int = 2) -> list[str]:
    '''
    '''
    ai_client = _genai_client()
    print(f"query : {query}")
    resp = ai_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    print(f"resp : {resp}")
    embedding = resp.embeddings[0].values
    print(f"embedding : {embedding}")
    chroma_client = get_chroma_client(chroma_path)
    collection = chroma_client.get_collection(COLLECTION_NAME)
    results = collection.query(query_embeddings=[embedding], n_results=top_k)
    return results["documents"][0] if results["documents"] else []


def stream_answer(
    query: str,
    history: list[dict],
    chroma_path: str,
    top_k: int = 2
) -> Generator[str, None, None]:
    chunks = retrieve_chunks(query, chroma_path, top_k)

    if not chunks:
        print("No chunks found=================================================")
        yield f"data: {NO_CONTEXT_REPLY}\n\n"
        yield "data: [DONE]\n\n"
        return

    messages = build_prompt(query, chunks, history)
    print(f"messages : {messages}")
    ai_client = _genai_client()

    for chunk in ai_client.models.generate_content_stream(
        model=GENERATION_MODEL,
        contents=messages,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
    ):
        if chunk.text:
            text = chunk.text.replace("\n", "\\n")
            yield f"data: {text}\n\n"

    yield "data: [DONE]\n\n"
