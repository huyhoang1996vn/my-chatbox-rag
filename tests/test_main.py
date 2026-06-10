import os
import pytest
from unittest.mock import patch

os.environ.setdefault("GEMINI_API_KEY", "fake-key-for-tests")
os.environ.setdefault("INGEST_SECRET", "test-secret")
os.environ.setdefault("CHROMA_PATH", "/tmp/test_chroma")

from fastapi.testclient import TestClient
import main


@pytest.fixture(scope="module")
def client():
    with patch("main.collection_exists", return_value=True):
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
    with patch("main.ingest", return_value=10), \
         patch("main.INGEST_SECRET", "test-secret"):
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

    assert len(captured["history"]) <= 6


def test_chat_malformed_request_returns_422(client):
    response = client.post("/chat", json={"wrong_field": "value"})
    assert response.status_code == 422
