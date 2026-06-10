# RAG Chatbox — ShareCV Collaborator ToS

**Date:** 2026-06-09
**Status:** Approved

## Overview

A FastAPI application providing a RAG-powered chatbot that answers questions about the ShareCV collaborator terms of service (https://sharecv.vn/collaborator-term-of-service). Responds in Vietnamese only. Targets ShareCV CTVs (headhunter collaborators) as the primary audience.

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  FastAPI App                     │
│                                                  │
│  GET /          → Chat UI (HTML/JS)              │
│  POST /chat     → RAG query endpoint             │
│  POST /ingest   → (re)load ToS into ChromaDB     │
│  GET /health    → healthcheck                    │
└────────────┬────────────────────────┬────────────┘
             │                        │
     ┌───────▼──────┐        ┌────────▼────────┐
     │   ChromaDB   │        │  Gemini API      │
     │  (local      │        │                  │
     │  persisted)  │        │  embeddings:     │
     │  ./chroma_db │        │  embedding-001   │
     │              │        │                  │
     │  collection: │        │  chat:           │
     │  sharecv_tos │        │  gemini-2.0-flash│
     └──────────────┘        └─────────────────┘
```

### Startup Flow

1. App starts → check if ChromaDB collection `sharecv_tos` exists
2. If missing → fetch ToS URL with httpx → chunk text (~500 tokens, 50-token overlap) → embed via Gemini `embedding-001` → persist to `./chroma_db`
3. If exists → skip ingestion, serve immediately

### Query Flow

1. User sends `POST /chat` with `message` + last 3 turns of `history`
2. Embed `message` via Gemini `embedding-001`
3. Cosine search ChromaDB → top 2 chunks
4. Build prompt: system (~80 tokens) + 2 chunks (~1,000 tokens) + history (~300 tokens) + question (~50 tokens) = ~1,430 tokens total
5. Stream response from `gemini-2.0-flash` via SSE
6. Client renders tokens as they arrive

## Project Structure

```
my-agents/
├── main.py           # FastAPI app, route definitions
├── rag.py            # Stateless RAG engine (embed → retrieve → generate)
├── ingest.py         # Fetch ToS, chunk text, store embeddings in Chroma
├── static/
│   └── index.html    # Chat UI — vanilla HTML/JS, SSE streaming, dark theme
├── chroma_db/        # Persisted ChromaDB (git-ignored)
├── .env              # Secrets and config
└── requirements.txt
```

## API Specification

### `POST /chat`

**Request:**
```json
{
  "message": "Tôi nhận thưởng như thế nào?",
  "history": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

**Response:** `text/event-stream` (SSE)
```
data: Theo điều khoản, bạn nhận...
data: [DONE]
```

### `POST /ingest`

Query param: `?secret=<INGEST_SECRET>`
Response: `{"status": "ok", "chunks": N}`

Allows re-ingestion if the ToS page is updated.

### `GET /`

Serves `static/index.html` — the chat UI.

### `GET /health`

Returns `{"status": "ok"}`.

## Chat UI

- Vanilla HTML/JS, no external CSS frameworks
- Dark-themed chat window
- Enter key or Send button to submit
- Streams response tokens via `EventSource` as they arrive
- Maintains last 3 turns of history in JS memory; sends with each request
- Mobile-friendly, ~100 lines of JS

## Configuration (`.env`)

```
GEMINI_API_KEY=your_key_here
INGEST_SECRET=your_secret_here
TOS_URL=https://sharecv.vn/collaborator-term-of-service
CHROMA_PATH=./chroma_db
TOP_K=2
MAX_HISTORY_TURNS=3
```

## Token Budget (per request)

| Component | Tokens |
|---|---|
| System prompt | ~80 |
| 2 retrieved chunks | ~1,000 |
| Last 3 turns of history | ~300 |
| User question | ~50 |
| **Total input** | **~1,430** |

## Error Handling

| Scenario | Behavior |
|---|---|
| Empty collection at startup | Auto-ingest runs immediately |
| Gemini API failure | HTTP 503 + `"Xin lỗi, hệ thống đang gặp sự cố. Vui lòng thử lại."` |
| No relevant chunks found | Answer with disclaimer: `"Tôi không tìm thấy thông tin liên quan trong điều khoản."` |
| Malformed request | HTTP 422 (Pydantic validation) |

## Dependencies

```
fastapi
uvicorn[standard]
chromadb
google-generativeai
httpx
python-dotenv
```

No LangChain, no LlamaIndex — 6 lean dependencies only.

## Language

All chatbot responses in **Vietnamese only**. System prompt instructs Gemini to answer exclusively in Vietnamese.
