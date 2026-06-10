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
    assert text[-100:].strip() in chunks[-1]
