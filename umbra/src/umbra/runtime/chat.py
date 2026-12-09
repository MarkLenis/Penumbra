"""A system and a user message as the model's own chat prompt, split into segments by role.

The Inspector generates from a free prompt. Sent as raw text, an instruct model such as Qwen3 only continues it
("hi" becomes "hi, i'm a user. how can i help you today?" and a leaked "Okay, I need to handle..."). ``chat_segments``
renders the GGUF's ``tokenizer.chat_template`` (Jinja, as llama.cpp's server does) with the thinking turned off where
the template knows the switch (Qwen3's ``enable_thinking``; ``thinking=True`` leaves it on), and returns the prompt as segments: the template's
markup, the system text and the user text. The caller tokenizes each segment on its own, the markup with special
tokens parsed and the two texts without, so every prompt token has a role and a user cannot type a role marker.
Without a template (the mock backend, an old GGUF) or when it does not render, ChatML is written by hand.
"""

from __future__ import annotations

from typing import Any

_SYS = "\x00UMBRA_SYSTEM\x00"
_USR = "\x00UMBRA_USER\x00"


def _chatml(system: str, user: str) -> str:
    out = f"<|im_start|>system\n{_SYS}<|im_end|>\n" if system else ""
    return out + f"<|im_start|>user\n{_USR}<|im_end|>\n<|im_start|>assistant\n"


def _render(template: str, system: str, user: str, thinking: bool = False) -> str:
    from jinja2.exceptions import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def _raise(msg: str) -> None:
        raise TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = _raise
    msgs: list[dict[str, Any]] = []
    if system:
        msgs.append({"role": "system", "content": _SYS})
    msgs.append({"role": "user", "content": _USR})
    return env.from_string(template).render(
        messages=msgs,
        add_generation_prompt=True,
        enable_thinking=bool(thinking),
        bos_token="",
        eos_token="",
    )


def chat_segments(template: str | None, system: str, user: str, thinking: bool = False) -> tuple[list[tuple[str, str]], str]:
    """``([(text, role), ...], source)``: role is ``template``, ``system`` or ``user``; source names the template used.

    The texts are placed through markers, so a template that edits a message's text falls back to ChatML.
    """
    text, source = "", "chatml"
    if template:
        try:
            text = _render(template, system, user, thinking)
            source = "gguf"
        except Exception:  # noqa: BLE001 (jinja2 missing, or a template it cannot render)
            text = ""
    if not text or text.count(_USR) != 1 or text.count(_SYS) != (1 if system else 0):
        text, source = _chatml(system, user), "chatml"
    segs: list[tuple[str, str]] = []
    rest = text
    for marker, role, value in ((_SYS, "system", system), (_USR, "user", user)):
        if marker not in rest:
            continue
        before, rest = rest.split(marker, 1)
        segs.append((before, "template"))
        segs.append((value, role))
    segs.append((rest, "template"))
    return [(t, r) for t, r in segs if t], source


def tokenize_chat(backend: Any, system: str, user: str, thinking: bool = False) -> tuple[list[int], list[str], str, str]:
    """The chat prompt's token ids, one role per token, its text and the template's source."""
    get = getattr(backend, "chat_template", None)
    template = get() if callable(get) else None
    segs, source = chat_segments(template, system, user, thinking)
    ids: list[int] = []
    roles: list[str] = []
    for i, (text, role) in enumerate(segs):
        part = backend.tokenize(text, add_bos=(i == 0), special=(role == "template"))
        ids.extend(int(t) for t in part)
        roles.extend([role] * len(part))
    return ids, roles, "".join(t for t, _ in segs), source
