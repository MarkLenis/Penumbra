from __future__ import annotations

from pathlib import Path

import pytest

from umbra.runtime.chat import chat_segments
from umbra.serve import WorkspaceV2

# The parts of Qwen3's template that matter here: ChatML turns, and the empty think block when thinking is off.
QWEN3_LIKE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
    "{%- endif %}"
)


def test_chat_segments_render_the_gguf_template_with_thinking_off() -> None:
    pytest.importorskip("jinja2")
    segs, source = chat_segments(QWEN3_LIKE, "You are a concise assistant.", "hi")
    assert source == "gguf"
    assert segs == [
        ("<|im_start|>system\n", "template"),
        ("You are a concise assistant.", "system"),
        ("<|im_end|>\n<|im_start|>user\n", "template"),
        ("hi", "user"),
        ("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "template"),
    ]


def test_chat_segments_leave_thinking_on_when_asked() -> None:
    pytest.importorskip("jinja2")
    segs, _ = chat_segments(QWEN3_LIKE, "", "hi", thinking=True)
    assert segs[-1] == ("<|im_end|>\n<|im_start|>assistant\n", "template")


def test_chat_segments_fall_back_to_chatml() -> None:
    segs, source = chat_segments(None, "", "hi")
    assert source == "chatml"
    assert [r for _, r in segs] == ["template", "user", "template"]
    segs, source = chat_segments("{{ broken", "S", "hi")
    assert source == "chatml" and [r for _, r in segs] == ["template", "system", "template", "user", "template"]


def test_stream_inspect_chat_gives_every_prompt_token_a_role(tmp_path: Path) -> None:
    ws = WorkspaceV2(tmp_path / "runs")
    try:
        ws.load_model("mock")
        events: list[tuple[str, dict]] = []
        ws.stream_inspect(prompt="hi there", system_prompt="Be brief.", max_tokens=2, chat=True, emit=lambda e, d: events.append((e, d)))
        prompt = [d for e, d in events if e == "token" and not d["is_generated"]]
        roles = [d["role"] for d in prompt]
        assert set(roles) == {"template", "system", "user"}
        assert "".join(d["token"] for d in prompt if d["role"] == "user").strip() == "hi there"
        assert events[0][1]["chat"] is True and events[0][1]["template"] == "chatml"
        # Raw text stays as it was: no roles from the server.
        events.clear()
        ws.stream_inspect(prompt="Q: x\nA:", max_tokens=1, emit=lambda e, d: events.append((e, d)))
        assert all("role" not in d for e, d in events if e == "token")
    finally:
        ws.unload_model()
