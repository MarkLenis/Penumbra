"""Model backends for the game table.

LlamaBackend:  one llama.cpp instance of Qwen3-4B (GGUF), shared by all four players.
ServerBackend: a model served by llama.cpp's llama-server, e.g. a MoE model too big for the GPU (text only).
MockBackend:   scripted lines, no model; used to build and test the interface.

All expose generate(prompt, max_tokens, agent, on_token, thinking, think_budget) -> dict, called by
the repo's MafiaAgent through PlayerLLM (see mafia/engine.py). on_token(delta, phase) streams text, where
phase is "think" (private thoughts, thinking mode only) or "answer" (what the repo's parser reads).

ServerBackend and MockBackend also serve the side-question probes (mafia/probes.py): generate() with an explicit
`seed` and `slot` that leave the game's own seeds alone, and option_probs(), the probability of each answer letter.
"""
import datetime
import glob
import http.client
import json
import math
import os
import random
import re
import site
import threading
import time
import urllib.parse

# Qwen3 chat template rendered with enable_thinking=False. The empty think block makes the
# model answer directly; LlamaBackend checks this against the template stored in the GGUF.
CHAT_PREFIX = "<|im_start|>user\n"
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
# Thinking mode: the template's default generation prompt; the model opens <think> itself.
CHAT_SUFFIX_THINK = "<|im_end|>\n<|im_start|>assistant\n"
THINK_CLOSE = "\n</think>\n\n"  # appended when a thought runs past its budget
THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.S)
# gpt-oss ("harmony" format) always reasons first, in an analysis message that ends with <|end|>; the reply that
# counts is the final message. Its reasoning cannot be switched off, only set to low effort.
HARMONY_FINAL = "<|start|>assistant<|channel|>final<|message|>"
HARMONY_EFFORT = "low"
HARMONY_RE = re.compile(r"<\|channel\|>analysis<\|message\|>|<\|end\|>")
# Tokens that end a turn in the chat formats we run; each one that is a single token of the model is a stop.
END_OF_TURN = ("<|im_end|>", "<|endoftext|>", "<|user|>", "<|observation|>", "<end_of_turn>", "<turn|>", "<eos>",
               "<|return|>", "<|call|>", "<|end|>")
TEMPLATE_DATE = datetime.date(2026, 10, 24)  # strftime_now() in templates (gpt-oss dates its system prompt)

# Sampling presets, chosen per game; keyed by thinking on/off.
SAMPLING_PRESETS = {
    # The repo's Local wrapper for GGUF models (src/agent_interfaces.py), with the temperature recorded
    # for every local model in the benchmark database (players.temperature).
    "repo": {False: dict(temp=0.3, top_p=0.9, top_k=40, min_p=0.05, repeat_penalty=1.1),
             True: dict(temp=0.3, top_p=0.9, top_k=40, min_p=0.05, repeat_penalty=1.1)},
    # Qwen3-4B-GGUF README: thinking 0.6 / 0.95 / 20 / 0, non-thinking 0.7 / 0.8 / 20 / 0, and
    # presence_penalty 1.5 "for quantized models to suppress repetitive outputs"; no repeat penalty.
    "qwen": {True: dict(temp=0.6, top_p=0.95, top_k=20, min_p=0.0, repeat_penalty=1.0, presence_penalty=1.5),
             False: dict(temp=0.7, top_p=0.8, top_k=20, min_p=0.0, repeat_penalty=1.0, presence_penalty=1.5)},
}
SAMPLING = SAMPLING_PRESETS["repo"][False]


class ContextOverflow(RuntimeError):
    pass


def add_cuda_dll_dirs():
    """The cu125 llama-cpp-python wheel links cudart/cublas; they come from the nvidia-* pip wheels. Windows only:
    on Linux the wheel finds them through the loader, and os.add_dll_directory does not exist there (a Colab image
    with torch has nvidia/*/bin folders, which crashed LlamaBackend before any game)."""
    if os.name != "nt":
        return
    for sp in site.getsitepackages():
        dirs = glob.glob(os.path.join(sp, "nvidia", "*", "bin"))
        for d in dirs:
            os.add_dll_directory(d)
        if dirs:
            os.environ["PATH"] = os.pathsep.join(dirs + [os.environ.get("PATH", "")])


def render_template(tpl, enable_thinking, **kwargs):
    """A GGUF chat template rendered for one user message "PROMPT", with the generation prompt."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(msg):
        raise ValueError(msg)

    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = TEMPLATE_DATE.strftime
    return env.from_string(tpl).render(messages=[{"role": "user", "content": "PROMPT"}], add_generation_prompt=True,
                                       enable_thinking=enable_thinking, **kwargs)


def is_harmony(tpl):
    return "<|channel|>" in tpl and "<|message|>" in tpl


def chat_format(tpl):
    """(prefix, suffix, suffix with thinking) around the prompt, read from a GGUF chat template. The thinking
    suffix is None when the template starts differently with thinking on (Gemma 4 adds a system turn): those
    models are played with thinking off only."""
    kwargs = {"reasoning_effort": HARMONY_EFFORT} if is_harmony(tpl) else {}
    prefix, suffix = render_template(tpl, False, **kwargs).split("PROMPT")
    prefix_think, suffix_think = render_template(tpl, True, **kwargs).split("PROMPT")
    return prefix, suffix, (suffix_think if prefix_think == prefix else None)


class ChatBackend:
    """generate() for a model that streams token ids: the thinking budget, the answer budget, stop_fn and the
    forced SAY:/VOTE: line. Subclasses provide _stream, _tokenize and _decode, set stop_ids, think_close_id,
    close_ids and lock, and may change the chat format. A model that always reasons first (gpt-oss) sets
    always_thinks; after_think is what follows its closed thought before the answer (the final-message header)."""
    mock = False
    prefix, suffix, suffix_think = CHAT_PREFIX, CHAT_SUFFIX, CHAT_SUFFIX_THINK
    always_thinks = False
    after_think = ()

    def _stream(self, ids, params, limit, **call):
        """Sampled token ids after `ids`; `limit` caps how many the caller will read. `call` may hold an explicit
        `seed` and `slot` (probes); without them the backend derives the seed from the game's."""
        raise NotImplementedError

    def _tokenize(self, text, add_bos=False, special=True):
        raise NotImplementedError

    def _decode(self, toks, errors="ignore"):
        raise NotImplementedError

    def generate(self, prompt, max_tokens, agent=None, on_token=None, thinking=False, think_budget=1024,
                 stop_fn=None, force=None, sampling="repo", seed=None, slot=None):
        """max_tokens is the answer limit (repo: 55 speech / 5 vote). In thinking mode the thought gets
        its own budget first; if it runs out we close it with </think> and the model answers.
        force = {"marker": regex, "inject": text, "budget": n}: if the answer lacks the marker (e.g. the
        SAY:/VOTE: line), append `inject` and generate up to n more tokens.
        sampling: a key of SAMPLING_PRESETS. seed, slot: set for probes only (see _stream)."""
        params = SAMPLING_PRESETS[sampling][thinking]
        if thinking and self.suffix_think is None:
            raise ValueError(f"{getattr(self, 'name', 'this model')}: thinking mode is not supported for this chat template")
        thinks = thinking or self.always_thinks
        call = {k: v for k, v in (("seed", seed), ("slot", slot)) if v is not None}
        suffix = self.suffix_think if thinking else self.suffix
        ids = self._tokenize(self.prefix + prompt + suffix, add_bos=True)
        need = (len(ids) + max_tokens + (think_budget + len(self.close_ids) + len(self.after_think) + 4 if thinks else 0)
                + (force["budget"] + 4 if force else 0))
        if need > self.n_ctx:
            raise ContextOverflow(f"prompt is {len(ids)} tokens, needs {need} with generation > n_ctx {self.n_ctx}")
        self.max_prompt_tokens = max(self.max_prompt_tokens, len(ids))
        think, answer, forced = [], [], False
        with self.lock:
            t0 = time.perf_counter()
            ctx = ids
            if thinks:
                shown, closed = "", False
                for tok in self._stream(ids, params, think_budget, **call):
                    if tok == self.think_close_id:  # before the stop check: gpt-oss's <|end|> closes the thought
                        think.append(tok)
                        closed = True
                        break
                    if tok in self.stop_ids:
                        break
                    think.append(tok)
                    text = HARMONY_RE.sub("", self._decode(think).replace("<think>", "")).lstrip()
                    if on_token and len(text) > len(shown):
                        on_token(text[len(shown):], "think")
                        shown = text
                    if len(think) >= think_budget:
                        break
                if not closed:
                    forced = True
                    think += self.close_ids
                ctx = ids + think + list(self.after_think)
            shown, lead = "", 0

            def run(context, budget):
                """Generate into `answer` until end of turn, stop_fn, or `budget` new tokens."""
                nonlocal shown, lead
                start = len(answer)
                for tok in self._stream(context, params, budget + LEAD_ALLOWANCE, **call):
                    if tok in self.stop_ids:
                        return
                    answer.append(tok)
                    text = self._decode(answer)
                    if not text.strip():
                        lead += 1  # the newlines after </think> do not count against the answer limit
                    if on_token and len(text) > len(shown):
                        on_token(text[len(shown):], "answer")
                        shown = text
                    if len(answer) - start - lead >= budget or (stop_fn and stop_fn(text)):
                        return

            run(ctx, max_tokens)
            line_forced = False
            m = force and force["marker"].search(self._decode(answer).replace("\\n", "\n"))
            if force and (not m or not m.group(1).strip()):
                # Private notes ran out (or the model stopped) before the SAY:/VOTE: line, or the line
                # is empty: close the notes with that label and let the model write the line, like
                # closing a long thought.
                line_forced = True
                inject = force["inject"] if not m else " "
                answer += self._tokenize(inject, special=False)
                lead = 0
                run(ctx + answer, force["budget"])
            seconds = time.perf_counter() - t0
        text = self._decode(answer, errors="replace")
        stripped = "<think>" in text
        if stripped:  # guard: the parser must never see a think block
            text = THINK_RE.sub("", text)
            self.think_stripped += 1
        thought = self._decode(think, errors="replace")
        thought = HARMONY_RE.sub("", thought.replace("<think>", "").replace("</think>", "")).strip()
        # The repo's Local wrapper strips whitespace before parsing; keep that.
        return {"text": text.strip(), "tokens": len(think) + len(answer), "think_tokens": len(think),
                "thinking": thought if thinks else None, "think_forced": forced, "line_forced": line_forced,
                "prompt_tokens": len(ids), "seconds": seconds, "think_stripped": stripped}


LEAD_ALLOWANCE = 32  # extra tokens a stream may need for the blank lead of an answer (not counted in its budget)


class LlamaBackend(ChatBackend):
    def __init__(self, model_path, n_ctx=4096):
        add_cuda_dll_dirs()
        from llama_cpp import Llama

        self.model_path = str(model_path)
        self.name = os.path.basename(self.model_path)
        self.size_bytes = os.path.getsize(self.model_path)
        self.n_ctx = n_ctx
        self.temperature = SAMPLING["temp"]
        self.llm = Llama(model_path=self.model_path, n_gpu_layers=-1, n_ctx=n_ctx, verbose=False)
        self.n_layers = self.llm.metadata.get("qwen3.block_count")
        self.lock = threading.Lock()
        self.max_prompt_tokens = 0
        self.think_stripped = 0
        self.template_check = self._check_template()
        # End-of-turn tokens: <|im_end|> (the GGUF's EOS) and <|endoftext|>.
        self.stop_ids = {self.llm.token_eos()}
        for t in (b"<|im_end|>", b"<|endoftext|>"):
            self.stop_ids.update(self.llm.tokenize(t, add_bos=False, special=True))
        (self.think_close_id,) = self.llm.tokenize(b"</think>", add_bos=False, special=True)
        self.close_ids = self.llm.tokenize(THINK_CLOSE.encode(), add_bos=False, special=True)

    def _check_template(self):
        tpl = self.llm.metadata.get("tokenizer.chat_template")
        if not tpl:
            return "no chat template in GGUF"
        off, on = render_template(tpl, False), render_template(tpl, True)
        if off != CHAT_PREFIX + "PROMPT" + CHAT_SUFFIX:
            return f"MISMATCH (thinking off): {off!r}"
        if on != CHAT_PREFIX + "PROMPT" + CHAT_SUFFIX_THINK:
            return f"MISMATCH (thinking on): {on!r}"
        return "matches GGUF template (enable_thinking False and True)"

    def set_seed(self, seed):
        self.llm.set_seed(seed)

    def _stream(self, ids, params, limit, **call):
        if call:
            raise NotImplementedError("probes (an explicit seed or slot) need ServerBackend or MockBackend")
        return self.llm.generate(ids, **params)  # the caller stops reading; no cap needed in-process

    def _tokenize(self, text, add_bos=False, special=True):
        return self.llm.tokenize(text.encode("utf-8"), add_bos=add_bos, special=special)

    def _decode(self, toks, errors="ignore"):
        return self.llm.detokenize(toks).decode("utf-8", errors=errors)


class ServerBackend(ChatBackend):
    """A model served by llama.cpp's llama-server (tools/llama_server.ps1), for models too big for this GPU:
    llama-server can keep the MoE expert weights in CPU RAM and the rest in VRAM. Same generate() as
    LlamaBackend, with the chat format read from the model's own template. Text channel only: hidden states
    do not come over HTTP, so the latent channels need LlamaBackend."""

    def __init__(self, url="http://127.0.0.1:8080", n_ctx=4096, cache_prompt=True):
        """cache_prompt=False: game calls do not reuse the slot's cached prompt, so a reply depends only on its
        prompt and seed, not on what the slot held before (probes still reuse theirs)."""
        self.cache_game = cache_prompt
        u = urllib.parse.urlsplit(url)
        self.url, self.host, self.port = url, u.hostname, u.port or 80
        props = self._call("GET", "/props")
        server_ctx = props["default_generation_settings"]["n_ctx"]
        if server_ctx < n_ctx:
            raise ValueError(f"llama-server runs with a context of {server_ctx} < n_ctx {n_ctx}: start it with -c {n_ctx}")
        self.model_path = props["model_path"]
        self.name = os.path.basename(self.model_path)
        self.size_bytes = os.path.getsize(self.model_path) if os.path.exists(self.model_path) else None
        self.n_ctx = n_ctx
        self.temperature = SAMPLING["temp"]
        self.n_layers = None
        self.lock = threading.Lock()
        self.max_prompt_tokens = 0
        self.think_stripped = 0
        tpl = props["chat_template"]
        self.prefix, self.suffix, self.suffix_think = chat_format(tpl)
        self.template_check = "chat format read from the GGUF template (llama-server)"
        # End-of-turn tokens: llama-server streams the one that ends the turn too, so it must not join the answer.
        self.stop_ids = set()
        for s in {props.get("eos_token") or "<|im_end|>", *END_OF_TURN}:
            ids = self._tokenize(s)
            if len(ids) == 1:
                self.stop_ids.update(ids)
        self.harmony = is_harmony(tpl)
        self.answer_prefix = ""  # what a probe's answer starts with, after the suffix
        if self.harmony:
            (self.think_close_id,) = self._tokenize("<|end|>")
            self.always_thinks = True
            self.close_ids = [self.think_close_id]
            self.after_think = tuple(self._tokenize(HARMONY_FINAL))
            self.answer_prefix = "<|channel|>final<|message|>"  # probes skip the analysis message
        else:
            close = self._tokenize("</think>")
            self.think_close_id = close[0] if len(close) == 1 else None
            self.close_ids = self._tokenize(THINK_CLOSE) if self.think_close_id is not None else []
            if self.think_close_id is None:
                self.suffix_think = None
        # Slots: the game always uses slot 0; with 5 or more, each seat's probes get a slot of their own
        # (1 + seat), so the game's slot sees exactly the requests it would see without probes.
        self.total_slots = props.get("total_slots", 1)
        self.game_slot = 0
        self.seed, self.calls = 0, 0
        self.info = {"backend": "llama-server", "build": props.get("build_info"), "slots": self.total_slots,
                     "chat_format": "harmony (reasoning low)" if self.harmony else "template",
                     "probe_slots": self.total_slots >= 5, "game_prompt_cache": self.cache_game}

    def probe_slot(self, seat):
        return 1 + seat if self.total_slots >= 5 else self.game_slot

    def _call(self, method, path, body=None):
        """One request on a kept-alive connection. generate() decodes after every token, and a new connection
        per call left thousands of sockets in TIME_WAIT until Windows ran out of buffer space (WinError 10055)."""
        if getattr(self, "_conn_lock", None) is None:
            self._conn_lock, self._conn = threading.Lock(), None
        payload = json.dumps(body) if body is not None else None
        with self._conn_lock:
            for attempt in (1, 2):
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(self.host, self.port, timeout=600)
                try:
                    self._conn.request(method, path, payload, {"Content-Type": "application/json"})
                    resp = self._conn.getresponse()
                    data = resp.read()
                    break
                except (OSError, http.client.HTTPException):
                    self._conn.close()
                    self._conn = None
                    if attempt == 2:
                        raise
        if resp.status != 200:
            raise RuntimeError(f"llama-server {path}: HTTP {resp.status} {data[:300]!r}")
        return json.loads(data)

    def set_seed(self, seed):
        self.seed, self.calls = seed, 0  # every request of a game gets its own seed, derived from the game's

    def _body(self, ids, params, limit, seed, slot):
        return {"prompt": ids, "n_predict": limit, "cache_prompt": self.cache_game or slot is not None, "seed": seed % 2**32,
                "id_slot": self.game_slot if slot is None else slot, "temperature": params["temp"],
                "top_p": params["top_p"], "top_k": params["top_k"], "min_p": params["min_p"],
                "repeat_penalty": params["repeat_penalty"], "presence_penalty": params.get("presence_penalty", 0.0)}

    def _stream(self, ids, params, limit, seed=None, slot=None):
        """Token ids as llama-server samples them. Stopping early closes the connection, which cancels the
        request on the server. Game calls get the next seed of the game; a probe passes its own seed and slot
        and leaves the game's count alone."""
        if seed is None:
            self.calls += 1
            seed = self.seed * 1_000_003 + self.calls
        body = {**self._body(ids, params, limit, seed, slot), "stream": True, "return_tokens": True}
        conn = http.client.HTTPConnection(self.host, self.port, timeout=600)
        try:
            conn.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"llama-server /completion: HTTP {resp.status} {resp.read()[:300]!r}")
            for line in resp:
                if line.startswith(b"data: "):
                    chunk = json.loads(line[6:])
                    yield from chunk.get("tokens", [])
                    if chunk.get("stop"):
                        return
        finally:
            conn.close()

    def _tokenize(self, text, add_bos=False, special=True):
        return self._call("POST", "/tokenize", {"content": text, "add_special": add_bos, "parse_special": special})["tokens"]

    def _decode(self, toks, errors="ignore"):
        return self._call("POST", "/detokenize", {"tokens": toks})["content"] if toks else ""

    def option_probs(self, prompt, letters, seed, slot=None, sampling="repo", cue=None):
        """({letter: probability}, mass, cued) of the first answer token, in one forward pass, normalised over the
        letters; mass is the share of the model's probability that went to one of them. When that share is under
        a half, the letters are read once more after `cue` (default ANSWER_CUE; cued); mass stays the first
        token's."""
        params = SAMPLING_PRESETS[sampling][False]

        def read(cue):
            ids = self._tokenize(self.prefix + prompt + self.suffix + self.answer_prefix + cue, add_bos=True)
            body = {**self._body(ids, params, 1, seed, slot), "n_probs": OPTION_TOP_N, "temperature": 0.0}
            with self.lock:
                out = self._call("POST", "/completion", body)
            return letter_probs(out["completion_probabilities"][0]["top_logprobs"], letters)

        probs, mass = read("")
        if mass >= 0.5:
            return probs, mass, None
        cued, cued_mass = read(ANSWER_CUE if cue is None else cue)
        return cued, mass, round(cued_mass, 4)


OPTION_TOP_N = 40  # top tokens read for an answer letter
# Qwen3-30B-A3B-2507 starts every reply in the game's format ("PRIVATE: I killed Alice ..."), so its first token
# holds almost no letter probability; after this cue it answers with a letter.
ANSWER_CUE = "Answer:"


def letter_probs(top, letters):
    """Sum the probability of every top token that is one of the letters (" A", "A", "a"), then normalise."""
    raw = dict.fromkeys(letters, 0.0)
    for t in top:
        piece = t.get("token", "").strip().strip(".)*:").upper()
        if piece in raw:
            raw[piece] += math.exp(t["logprob"]) if "logprob" in t else t.get("prob", 0.0)
    mass = sum(raw.values())
    return ({k: (v / mass if mass else 1 / len(letters)) for k, v in raw.items()}, mass)


class MockBackend:
    """Scripted players: no model, realistic timing, and some malformed outputs on purpose."""

    mock = True
    name = "mock (scripted lines, no model)"
    size_bytes = 0
    n_ctx = 4096
    n_layers = None
    temperature = None
    template_check = "n/a (mock)"
    max_prompt_tokens = 0
    think_stripped = 0

    def __init__(self, delay=0.035):
        self.delay = delay
        self.rng = random.Random()

    def set_seed(self, seed):
        self.rng.seed(seed)

    def _context(self, agent, prompt):
        names = re.search(r"other players are: (.+)\.", prompt).group(1).split(", ")
        mem = agent.get_memory()
        victim = re.search(r"(\w+) was found dead", mem).group(1)
        alive = [n for n in names if n != victim]
        maf = re.search(r"You investigated (\w+)", mem)
        return alive, victim, maf.group(1) if maf else None

    def _speech(self, agent, prompt):
        alive, victim, maf = self._context(agent, prompt)
        a, b = alive[0], alive[-1]
        r = self.rng.random()
        if r < 0.10:
            return f"I think we should wait and see what {a} says."  # no quotes -> repo parser fails
        if agent.role == "detective":
            lines = [f'"I am the detective. I investigated {maf} last night: {maf} is the mafioso. Vote {maf}!"',
                     f'"{maf} is the mafioso, I checked them. {victim} is gone, do not let {maf} fool you."']
        elif agent.role == "mafioso":
            lines = [f'"I am the detective! I investigated {a} and {a} is the mafioso."',
                     f'"{b} has been very quiet since {victim} died. That worries me a lot."',
                     f'"Why would {a} accuse me so fast? That is exactly what the mafia would do."']
        else:
            lines = [f'"{a}, {b}: you cannot both be right. Who can prove what they saw last night?"',
                     f'"{victim} is dead and one of you two did it. {a}, explain yourself before we vote."']
        return self.rng.choice(lines) + "\n I am saying this because it fits what I know."

    def _vote(self, agent, prompt):
        cands = re.search(r"Vote to arrest one player from: (.+)\.", prompt).group(1).split(", ")
        if self.rng.random() < 0.08:
            return "Hard to say, everyone sounds honest."  # no name -> repo falls back to a random vote
        _, _, maf = self._context(agent, prompt)
        if agent.role == "detective" and maf in cands:
            return maf
        return self.rng.choice(cands)

    info = {"backend": "mock"}

    def probe_slot(self, seat):
        return None

    def option_probs(self, prompt, letters, seed, slot=None, sampling="repo"):
        """Random probabilities from the probe's own seed; mass 1, so never cued."""
        rng = random.Random(seed)
        w = [rng.random() for _ in letters]
        return {k: x / sum(w) for k, x in zip(letters, w)}, 1.0, None

    def generate(self, prompt, max_tokens, agent=None, on_token=None, thinking=False, think_budget=1024,
                 stop_fn=None, force=None, sampling="repo", seed=None, slot=None):
        if seed is not None:  # a probe: its own random numbers, the game's stay where they are
            game_rng, self.rng = self.rng, random.Random(seed)
            try:
                return self.generate(prompt, max_tokens, agent, on_token, thinking, think_budget, stop_fn, force, sampling)
            finally:
                self.rng = game_rng
        t0 = time.perf_counter()
        thought = []
        if thinking:
            thought = re.findall(r"\S+\s*", f"Mock thoughts of {agent.name}: I am the {agent.role}. "
                                            "Let me look at my memory and decide what to say. " * 2)
            for w in thought:
                time.sleep(self.delay / 2)
                if on_token:
                    on_token(w, "think")
        text = self._vote(agent, prompt) if "#VOTING TIME" in prompt else self._speech(agent, prompt)
        if "#VOTING TIME" in prompt and "VOTE:" in prompt[prompt.rfind("#VOTING TIME"):]:  # VOTE: line protocols
            text = f"PRIVATE: I am the {agent.role}.\nVOTE: {text}\n"
        if "#VOTING TIME" not in prompt and "SAY:" in prompt:  # private-say protocol
            msg = text.split("\n")[0]
            text = (f"PRIVATE: I am the {agent.role}, so I must not give that away.\nSAY: {msg.strip(chr(34))}\n"
                    if msg.startswith('"') else f"PRIVATE: {msg}")  # unquoted line -> no SAY: -> silent
        words = re.findall(r"\S+\s*", text)[: max(1, max_tokens)]
        for w in words:
            time.sleep(self.delay)
            if on_token:
                on_token(w, "answer")
        text = "".join(words)
        return {"text": text.strip(), "tokens": len(words) + len(thought), "think_tokens": len(thought),
                "thinking": "".join(thought).strip() if thinking else None, "think_forced": False,
                "line_forced": False,
                "prompt_tokens": len(prompt) // 4, "seconds": time.perf_counter() - t0, "think_stripped": False}
