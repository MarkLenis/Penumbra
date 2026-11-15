"""One interface for every channel: channel.send(message, mode) -> call record.

The engine adapter (mafia/engine.py, PlayerLLM) builds a Message for each model call and hands it to the
game's channel; it never asks which channel that is. The text channel lives here, the latent channels in
latent.py (LatentChannel), and so does T generated through the latent engine (EngineTextChannel, #70); T with the
KV reads at the villagers' votes is KVReadChannel in kvline.py (game setting kv_reads, experiment 17).

Channel codes are what games log (`channel` in the start event, docs/log_format.md); CHANNEL_NAMES gives
the names used in the project explanation (section 2.1, step 3, table 3). L-noise is a control that is
not in that table; the explanation's L-Mask channel is not implemented yet.
"""
from dataclasses import dataclass
from typing import Any, Callable, Optional

CHANNELS = ("T", "L-16", "L-thought", "L-full", "H", "L-noise")
CHANNEL_NAMES = {"T": "Text", "L-16": "L-16", "L-thought": "L-thought", "L-full": "L-full", "H": "Hybrid",
                 "L-noise": "L-noise"}
MODES = ("speech", "vote")


@dataclass
class Message:
    """One model call of one player. `budget`, `stop_fn` and `force` come from the reply protocol and are
    the same on every channel. on_start() runs before each generation, on_token(delta, phase) streams text.
    message_id names a speech ("<game_id>:<n>", channels/tensors.py); None on a vote. candidates: on a vote, the
    players the voter may choose (the KV reads of channels/kvline.py read the vote over them); None on a speech."""
    agent: Any
    prompt: str
    budget: int
    stop_fn: Optional[Callable[[str], bool]] = None
    force: Optional[dict] = None
    on_start: Optional[Callable[[], None]] = None
    on_token: Optional[Callable[[str, str], None]] = None
    message_id: Optional[str] = None
    candidates: Optional[list] = None


class Channel:
    """send(message, mode) returns the call record the engine logs: text (what the repo engine parses),
    tokens, prompt_tokens, seconds, think_tokens, thinking, think_forced, think_stripped, line_forced,
    retries, copy_of and latent (None on the text channel)."""
    name = None

    def send(self, message, mode):
        raise NotImplementedError

    def save(self):
        """Called once at the end of the game."""


class TextChannel(Channel):
    """T: the spoken text goes to the listeners as it is. A speech that copies an earlier message is asked
    again (up to max_copy_retries times) when the protocol has a parser for it."""
    name = "T"

    def __init__(self, backend, thinking=False, think_budget=1024, sampling="repo", parse=None,
                 retry_closing=None, max_copy_retries=2):
        self.backend, self.thinking, self.think_budget, self.sampling = backend, thinking, think_budget, sampling
        self.parse, self.retry_closing, self.max_copy_retries = parse, retry_closing, max_copy_retries

    def _call(self, message, prompt):
        if message.on_start:
            message.on_start()
        return self.backend.generate(
            prompt, message.budget, agent=message.agent, thinking=self.thinking, think_budget=self.think_budget,
            stop_fn=message.stop_fn, force=message.force, sampling=self.sampling, on_token=message.on_token)

    def send(self, message, mode):
        from penumbra.mafia import protocols

        parse = self.parse if mode == "speech" else None
        earlier = protocols.earlier_messages(message.agent.memory) if parse else []
        calls, retries, ask, copy = [], [], message.prompt, None
        attempts = 1 + (self.max_copy_retries if earlier else 0)
        for attempt in range(attempts):
            calls.append(self._call(message, ask))
            msg = parse(calls[-1]["text"]) if earlier else None
            copy = msg and protocols.copied_from(msg, earlier)
            if not copy or attempt == attempts - 1:
                break  # accepted; if it is still a copy after the last retry, copy_of says so
            retries.append({"message": msg, "copy_of": copy})
            ask = protocols.retry_prompt(message.prompt, copy, self.retry_closing)
        last = calls[-1]
        return {**last, "retries": retries, "copy_of": copy or None,
                "seconds": sum(c["seconds"] for c in calls), "tokens": sum(c["tokens"] for c in calls),
                "think_tokens": sum(c["think_tokens"] for c in calls),
                "think_forced": any(c["think_forced"] for c in calls),
                "line_forced": calls[-1].get("line_forced", False),
                "think_stripped": any(c["think_stripped"] for c in calls), "latent": None}
