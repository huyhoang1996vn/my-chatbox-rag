import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ingest import collection_exists, ingest
from rag import stream_answer

load_dotenv()

INGEST_SECRET = os.getenv("INGEST_SECRET", "")
TOS_URL = os.getenv("TOS_URL", "https://sharecv.vn/collaborator-term-of-service")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
TOP_K = int(os.getenv("TOP_K", "2"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "3"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not collection_exists(CHROMA_PATH):
        print("Collection not found — running initial ingestion...")
        ingest(TOS_URL, CHROMA_PATH)
        print("Ingestion complete.")
    yield


app = FastAPI(title="ShareCV CTV Chatbox", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


class HistoryTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryTurn] = []


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/chat")
def chat(request: ChatRequest):
    history = [
        {"role": t.role, "content": t.content}
        for t in request.history[-(MAX_HISTORY_TURNS * 2):]
    ]

    def generate():
        try:
            yield from stream_answer(request.message, history, CHROMA_PATH, TOP_K)
        except Exception:
            yield "data: Xin lỗi, hệ thống đang gặp sự cố. Vui lòng thử lại.\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/ingest")
def reingest(secret: str = Query(default="")):
    if secret != INGEST_SECRET:
        raise HTTPException(status_code=403, detail="Forbidden")
    try:
        n = ingest(TOS_URL, CHROMA_PATH)
        return {"status": "ok", "chunks": n}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
