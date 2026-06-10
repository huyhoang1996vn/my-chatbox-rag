# RAG Chatbox — ShareCV Collaborator ToS Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a FastAPI app with a custom RAG pipeline (ChromaDB + Gemini 2.0 Flash) that answers Vietnamese questions about the ShareCV collaborator terms of service, with a built-in streaming chat UI.

**Architecture:** On startup, fetch the ToS URL, chunk the text, embed via Gemini `embedding-001`, and persist to ChromaDB. On each `/chat` request, embed the query, retrieve top-2 chunks, build a lean Vietnamese prompt (~1,430 tokens), and stream the Gemini 2.0 Flash response back via SSE.

**Tech Stack:** FastAPI, ChromaDB, google-generativeai, httpx, python-dotenv, pytest

---

## File Map

| File | Responsibility |
|---|---|
| `requirements.txt` | All dependencies |
| `.env.example` | Config template |
| `.gitignore` | Ignore chroma_db, .env |
| `ingest.py` | `chunk_text`, `fetch_tos`, `get_chroma_client`, `ingest`, `collection_exists` |
| `rag.py` | `build_prompt`, `retrieve_chunks`, `stream_answer` |
| `main.py` | FastAPI app, lifespan, routes: GET `/`, GET `/health`, POST `/chat`, POST `/ingest` |
| `static/index.html` | Dark-themed chat UI, vanilla JS, SSE fetch streaming |
| `tests/__init__.py` | Empty |
| `tests/test_ingest.py` | Tests for `chunk_text` |
| `tests/test_rag.py` | Tests for `build_prompt` |
| `tests/test_main.py` | Tests for HTTP routes with mocks |

---

## Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `static/` directory
- Create: `tests/__init__.py`

- [ ] **Step 1: Create `requirements.txt`**

```
fastapi
uvicorn[standard]
chromadb
google-generativeai
httpx
python-dotenv
pytest
pytest-asyncio
httpx
```

- [ ] **Step 2: Create `.env.example`**

```
GEMINI_API_KEY=your_gemini_api_key_here
INGEST_SECRET=your_secret_here
TOS_URL=https://sharecv.vn/collaborator-term-of-service
CHROMA_PATH=./chroma_db
TOP_K=2
MAX_HISTORY_TURNS=3
```

- [ ] **Step 3: Create `.gitignore`**

```
chroma_db/
.env
__pycache__/
*.pyc
.pytest_cache/
```

- [ ] **Step 4: Create `static/` directory and empty `tests/__init__.py`**

```bash
mkdir -p static tests
touch tests/__init__.py
```

- [ ] **Step 5: Install dependencies**

```bash
pip install -r requirements.txt
```

Expected: packages install without errors.

- [ ] **Step 6: Create `.env` from example**

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY to your real key
```

- [ ] **Step 7: Commit**

```bash
git init
git add requirements.txt .env.example .gitignore tests/__init__.py
git commit -m "chore: project scaffolding"
```

---

## Task 2: Text Chunking (TDD)

**Files:**
- Create: `ingest.py`
- Create: `tests/test_ingest.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_ingest.py`:

```python
import pytest
from ingest import chunk_text


def test_chunk_text_short_text_is_single_chunk():
    text = "a" * 100
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) == 1
    assert chunks[0] == "a" * 100


def test_chunk_text_produces_multiple_chunks():
    text = "a" * 1000
    chunks = chunk_text(text, chunk_size=400, overlap=100)
    assert len(chunks) > 1


def test_chunk_text_each_chunk_within_size():
    text = "x" * 2000
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    for chunk in chunks:
        assert len(chunk) <= 500


def test_chunk_text_overlap_is_correct():
    # With chunk_size=400, overlap=100: second chunk starts at index 300
    text = "abcdefghij" * 100  # 1000 chars
    chunks = chunk_text(text, chunk_size=400, overlap=100)
    assert chunks[1] == text[300:700]


def test_chunk_text_skips_empty_chunks():
    text = "a" * 100
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert all(c.strip() for c in chunks)


def test_chunk_text_covers_full_text():
    text = "word " * 200  # 1000 chars
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    # Last chunk should contain the end of the text
    assert text[-100:].strip() in chunks[-1]
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_ingest.py -v
```

Expected: `ModuleNotFoundError: No module named 'ingest'`

- [ ] **Step 3: Create `ingest.py` with `chunk_text`**

```python
import os
import re
import httpx
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

COLLECTION_NAME = "sharecv_tos"
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150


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
        client.get_collection(COLLECTION_NAME)
        return True
    except Exception:
        return False


def ingest(url: str, chroma_path: str) -> int:
    text = fetch_tos(url)
    chunks = chunk_text(text)

    client = get_chroma_client(chroma_path)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    for i, chunk in enumerate(chunks):
        result = genai.embed_content(
            model="models/embedding-001",
            content=chunk,
            task_type="retrieval_document"
        )
        collection.add(
            ids=[f"chunk_{i}"],
            embeddings=[result["embedding"]],
            documents=[chunk]
        )

    return len(chunks)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_ingest.py -v
```

Expected: 6 tests PASSED.

- [ ] **Step 5: Commit**

```bash
git add ingest.py tests/test_ingest.py
git commit -m "feat: add text chunking and ToS ingestion"
```

---

## Task 3: RAG Engine — Prompt Builder (TDD)

**Files:**
- Create: `rag.py`
- Create: `tests/test_rag.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_rag.py`:

```python
from rag import build_prompt, NO_CONTEXT_REPLY


def test_build_prompt_no_history_returns_one_message():
    messages = build_prompt("Câu hỏi?", ["chunk 1", "chunk 2"], [])
    assert len(messages) == 1
    assert messages[0]["role"] == "user"


def test_build_prompt_includes_all_chunks():
    messages = build_prompt("Q?", ["chunk A", "chunk B"], [])
    content = messages[0]["parts"][0]
    assert "chunk A" in content
    assert "chunk B" in content


def test_build_prompt_includes_separator_between_chunks():
    messages = build_prompt("Q?", ["chunk A", "chunk B"], [])
    content = messages[0]["parts"][0]
    assert "---" in content


def test_build_prompt_includes_query():
    messages = build_prompt("Tôi nhận thưởng như thế nào?", ["chunk"], [])
    content = messages[0]["parts"][0]
    assert "Tôi nhận thưởng như thế nào?" in content


def test_build_prompt_with_history_maps_assistant_to_model():
    history = [
        {"role": "user", "content": "Xin chào"},
        {"role": "assistant", "content": "Chào bạn"}
    ]
    messages = build_prompt("New Q", ["chunk"], history)
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "model"


def test_build_prompt_with_history_has_correct_length():
    history = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "A2"},
    ]
    messages = build_prompt("Q3", ["chunk"], history)
    # 4 history turns + 1 current = 5
    assert len(messages) == 5


def test_no_context_reply_is_vietnamese():
    assert "không" in NO_CONTEXT_REPLY.lower() or "tôi" in NO_CONTEXT_REPLY.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_rag.py -v
```

Expected: `ModuleNotFoundError: No module named 'rag'`

- [ ] **Step 3: Create `rag.py` with `build_prompt`, `retrieve_chunks`, `stream_answer`**

```python
import os
from typing import Generator
import google.generativeai as genai
from dotenv import load_dotenv
from ingest import get_chroma_client, COLLECTION_NAME

load_dotenv()

SYSTEM_PROMPT = (
    "Bạn là trợ lý hỗ trợ Cộng Tác Viên (CTV) của ShareCV.vn. "
    "Chỉ trả lời dựa trên nội dung điều khoản được cung cấp bên dưới. "
    "Trả lời bằng tiếng Việt, ngắn gọn và chính xác. "
    "Nếu thông tin không có trong điều khoản, hãy nói: "
    "'Tôi không tìm thấy thông tin liên quan trong điều khoản.'"
)

NO_CONTEXT_REPLY = "Tôi không tìm thấy thông tin liên quan trong điều khoản."


def build_prompt(query: str, chunks: list[str], history: list[dict]) -> list[dict]:
    context = "\n\n---\n\n".join(chunks)
    messages = []

    for turn in history:
        role = "model" if turn["role"] == "assistant" else "user"
        messages.append({"role": role, "parts": [turn["content"]]})

    user_content = f"Điều khoản tham khảo:\n{context}\n\nCâu hỏi: {query}"
    messages.append({"role": "user", "parts": [user_content]})

    return messages


def retrieve_chunks(query: str, chroma_path: str, top_k: int = 2) -> list[str]:
    result = genai.embed_content(
        model="models/embedding-001",
        content=query,
        task_type="retrieval_query"
    )
    embedding = result["embedding"]

    client = get_chroma_client(chroma_path)
    collection = client.get_collection(COLLECTION_NAME)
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
        yield f"data: {NO_CONTEXT_REPLY}\n\n"
        yield "data: [DONE]\n\n"
        return

    messages = build_prompt(query, chunks, history)
    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash",
        system_instruction=SYSTEM_PROMPT
    )

    response = model.generate_content(messages, stream=True)
    for chunk in response:
        if chunk.text:
            text = chunk.text.replace("\n", "\\n")
            yield f"data: {text}\n\n"

    yield "data: [DONE]\n\n"
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_rag.py -v
```

Expected: 7 tests PASSED.

- [ ] **Step 5: Commit**

```bash
git add rag.py tests/test_rag.py
git commit -m "feat: add RAG engine with prompt builder and streaming"
```

---

## Task 4: FastAPI App

**Files:**
- Create: `main.py`
- Create: `tests/test_main.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_main.py`:

```python
import os
import pytest
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")
os.environ.setdefault("INGEST_SECRET", "test-secret")
os.environ.setdefault("CHROMA_PATH", "/tmp/test_chroma")

# Import main at module level so all tests share the same app instance.
# Lifespan runs when TestClient enters context, so patch main.collection_exists
# (the name already bound in main's namespace) and main.genai.configure there.
from fastapi.testclient import TestClient
import main


@pytest.fixture(scope="module")
def client():
    with patch("main.collection_exists", return_value=True), \
         patch("main.genai.configure"):
        with TestClient(main.app) as c:
            yield c


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_index_returns_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_ingest_rejects_wrong_secret(client):
    response = client.post("/ingest?secret=wrongsecret")
    assert response.status_code == 403


def test_ingest_accepts_correct_secret(client):
    with patch("main.ingest", return_value=10) as mock_ingest:
        response = client.post("/ingest?secret=test-secret")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "chunks": 10}


def test_chat_returns_event_stream(client):
    def fake_stream(*args, **kwargs):
        yield "data: Xin chào\n\n"
        yield "data: [DONE]\n\n"

    with patch("main.stream_answer", side_effect=fake_stream):
        response = client.post(
            "/chat",
            json={"message": "test", "history": []}
        )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]


def test_chat_trims_history_to_max_turns(client):
    long_history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"}
        for i in range(10)
    ]

    captured = {}

    def fake_stream(query, history, chroma_path, top_k):
        captured["history"] = history
        yield "data: ok\n\n"
        yield "data: [DONE]\n\n"

    with patch("main.stream_answer", side_effect=fake_stream):
        client.post("/chat", json={"message": "q", "history": long_history})

    # MAX_HISTORY_TURNS=3 means at most 6 turns (3 user + 3 assistant)
    assert len(captured["history"]) <= 6


def test_chat_malformed_request_returns_422(client):
    response = client.post("/chat", json={"wrong_field": "value"})
    assert response.status_code == 422
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_main.py -v
```

Expected: `ModuleNotFoundError: No module named 'main'`

- [ ] **Step 3: Create `main.py`**

```python
import os
from contextlib import asynccontextmanager

import google.generativeai as genai
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ingest import collection_exists, ingest
from rag import stream_answer

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
INGEST_SECRET = os.getenv("INGEST_SECRET", "")
TOS_URL = os.getenv("TOS_URL", "https://sharecv.vn/collaborator-term-of-service")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
TOP_K = int(os.getenv("TOP_K", "2"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "3"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    genai.configure(api_key=GEMINI_API_KEY)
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_main.py -v
```

Expected: 7 tests PASSED.

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add FastAPI app with chat, ingest, and health routes"
```

---

## Task 5: Chat UI

**Files:**
- Create: `static/index.html`

- [ ] **Step 1: Create `static/index.html`**

```html
<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ShareCV — Hỏi Đáp Điều Khoản CTV</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #1a1a2e;
      color: #e0e0e0;
      font-family: system-ui, -apple-system, sans-serif;
      height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      background: #16213e;
      padding: 14px 20px;
      border-bottom: 1px solid #0f3460;
      flex-shrink: 0;
    }
    header h1 { font-size: 1.05rem; color: #e94560; }
    header p { font-size: 0.78rem; color: #8888aa; margin-top: 3px; }
    #messages {
      flex: 1;
      overflow-y: auto;
      padding: 16px 20px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .msg {
      max-width: 82%;
      padding: 10px 14px;
      border-radius: 12px;
      line-height: 1.55;
      font-size: 0.92rem;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .user {
      align-self: flex-end;
      background: #0f3460;
      border-bottom-right-radius: 3px;
    }
    .assistant {
      align-self: flex-start;
      background: #16213e;
      border: 1px solid #0f3460;
      border-bottom-left-radius: 3px;
    }
    .assistant.streaming { border-color: #e94560; }
    #input-area {
      background: #16213e;
      border-top: 1px solid #0f3460;
      padding: 12px 16px;
      display: flex;
      gap: 8px;
      flex-shrink: 0;
    }
    #input {
      flex: 1;
      background: #1a1a2e;
      border: 1px solid #0f3460;
      color: #e0e0e0;
      padding: 9px 13px;
      border-radius: 8px;
      font-size: 0.92rem;
      resize: none;
      font-family: inherit;
    }
    #input:focus { outline: none; border-color: #e94560; }
    #send {
      background: #e94560;
      color: #fff;
      border: none;
      padding: 9px 18px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.92rem;
      white-space: nowrap;
      flex-shrink: 0;
    }
    #send:disabled { opacity: 0.45; cursor: not-allowed; }
    @media (max-width: 480px) {
      .msg { max-width: 95%; }
    }
  </style>
</head>
<body>
  <header>
    <h1>ShareCV — Hỏi Đáp Điều Khoản CTV</h1>
    <p>Đặt câu hỏi về điều khoản &amp; điều kiện dành cho Cộng Tác Viên</p>
  </header>

  <div id="messages">
    <div class="msg assistant">Xin chào! Tôi có thể giải đáp các câu hỏi về điều khoản Cộng Tác Viên của ShareCV. Bạn muốn hỏi gì?</div>
  </div>

  <div id="input-area">
    <textarea id="input" rows="1" placeholder="Nhập câu hỏi của bạn..." maxlength="500"></textarea>
    <button id="send">Gửi</button>
  </div>

  <script>
    const messagesEl = document.getElementById('messages');
    const inputEl    = document.getElementById('input');
    const sendBtn    = document.getElementById('send');
    const MAX_HISTORY = 3;

    let history    = [];
    let isStreaming = false;

    function addMessage(role, content) {
      const div = document.createElement('div');
      div.className = 'msg ' + role;
      div.textContent = content;
      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return div;
    }

    async function sendMessage() {
      const text = inputEl.value.trim();
      if (!text || isStreaming) return;

      isStreaming     = true;
      sendBtn.disabled = true;
      inputEl.value   = '';

      addMessage('user', text);
      const assistantDiv = addMessage('assistant', '');
      assistantDiv.classList.add('streaming');

      try {
        const response = await fetch('/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: text,
            history: history.slice(-(MAX_HISTORY * 2))
          })
        });

        const reader  = response.body.getReader();
        const decoder = new TextDecoder();
        let fullText  = '';
        let buffer    = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop(); // keep incomplete last line

          for (const line of lines) {
            if (!line.startsWith('data: ')) continue;
            const data = line.slice(6);
            if (data === '[DONE]') continue;
            fullText += data.replace(/\\n/g, '\n');
            assistantDiv.textContent = fullText;
            messagesEl.scrollTop = messagesEl.scrollHeight;
          }
        }

        assistantDiv.classList.remove('streaming');
        history.push({ role: 'user',      content: text });
        history.push({ role: 'assistant', content: fullText });
        if (history.length > MAX_HISTORY * 2) {
          history = history.slice(-(MAX_HISTORY * 2));
        }
      } catch (err) {
        assistantDiv.textContent = 'Lỗi kết nối. Vui lòng thử lại.';
        assistantDiv.classList.remove('streaming');
      } finally {
        isStreaming      = false;
        sendBtn.disabled = false;
        inputEl.focus();
      }
    }

    sendBtn.addEventListener('click', sendMessage);
    inputEl.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });
    // Auto-resize textarea
    inputEl.addEventListener('input', () => {
      inputEl.style.height = 'auto';
      inputEl.style.height = Math.min(inputEl.scrollHeight, 120) + 'px';
    });
  </script>
</body>
</html>
```

- [ ] **Step 2: Run all tests to confirm nothing broken**

```bash
pytest tests/ -v
```

Expected: all tests PASSED.

- [ ] **Step 3: Commit**

```bash
git add static/index.html
git commit -m "feat: add dark-themed streaming chat UI"
```

---

## Task 6: Smoke Test — Run the App

**Files:** None (manual verification)

- [ ] **Step 1: Start the server**

```bash
uvicorn main:app --reload --port 8000
```

Expected output:
```
Collection not found — running initial ingestion...
Ingestion complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

- [ ] **Step 2: Check health endpoint**

```bash
curl http://localhost:8000/health
```

Expected: `{"status":"ok"}`

- [ ] **Step 3: Open the chat UI**

Open `http://localhost:8000` in a browser.
Expected: dark-themed chat window with a welcome message in Vietnamese.

- [ ] **Step 4: Test a question**

Type: `Tôi nhận thưởng bao nhiêu phần trăm khi giới thiệu ứng viên thành công?`

Expected: streamed Vietnamese response mentioning **40%** reward percentage from the ToS.

- [ ] **Step 5: Test an out-of-scope question**

Type: `Lương tối thiểu ở Hà Nội là bao nhiêu?`

Expected: response containing `Tôi không tìm thấy thông tin liên quan trong điều khoản.`

- [ ] **Step 6: Run full test suite one final time**

```bash
pytest tests/ -v
```

Expected: all tests PASSED, 0 failures.

- [ ] **Step 7: Final commit**

```bash
git add -A
git commit -m "feat: complete RAG chatbox for ShareCV collaborator ToS"
```
