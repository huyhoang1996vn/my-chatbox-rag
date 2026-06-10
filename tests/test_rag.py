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
    assert len(messages) == 5


def test_no_context_reply_is_vietnamese():
    assert "không" in NO_CONTEXT_REPLY.lower() or "tôi" in NO_CONTEXT_REPLY.lower()
