"""Runs one Mini-Mafia game with the repo's own engine and turns it into table events.

Nothing in the repo is modified. We call mini_mafia.create_mini_mafia_game() and game.play()
exactly as the benchmark does, and observe the game from outside:
  * each agent's .llm is swapped for PlayerLLM, which sends the engine's prompt through the game's
    channel (channel.send(message, mode), the same call for every channel) to our backend (one shared
    model) and streams tokens to the browser. On a latent channel, `latent_roles` names the roles whose
    speeches go over it; the other players speak text (#55, the single-role runs that separate m, d, v).
    On T, `text_runtime` "latent" generates every reply through the latent engine instead of the backend (#70);
    there, `kv_reads` adds the counterfactual KV reads at each villager's vote (channels/kvline.py, experiment 17),
    which never change the game, and `kv_relay` makes each read also export the voter's own cells (experiment 18);
    `phrase_reads` teacher-forces fixed claims into a copy of every living player's context before the first
    speech (channels/phrases.py, experiment 22), which never change the game either. On L-16 and L-noise,
    `replace_reads` reads each villager's vote again with the mafioso's latent messages replaced (channels/replace.py,
    experiment 20), which never changes the game;
  * each agent's message()/vote() is wrapped to emit one event after the engine has parsed the
    response (parse results come from the engine's own game_sequence log);
  * with speaking_order "balanced" (#72), the order of each discussion round is set from the game index
    (balanced_orders) by standing in for the `random` module that src/main.py shuffles the players with.
"""
import contextlib
import hashlib
import io
import itertools
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT / "third_party" / "llm-mafia-game"
if not (REPO / "src" / "main.py").is_file():
    # The engine is not committed (no licence upstream, third_party/README.md): fetch it once, at the pinned commit.
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import fetch_mafia_game
        print(f"engine: {REPO} is missing; fetching it (tools/fetch_mafia_game.py)", file=sys.stderr)
        fetch_mafia_game.fetch()
    except Exception as e:
        raise ImportError(f"The Mini-Mafia engine is not in {REPO} and could not be fetched ({e}): "
                          "run python tools/fetch_mafia_game.py (third_party/README.md)") from e
    finally:
        sys.path.remove(str(ROOT / "tools"))
for p in (REPO, REPO / "mini-mafia-benchmark"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mini_mafia import create_mini_mafia_game  # noqa: E402  (repo engine)
from src import agent_interfaces, prompt_utils  # noqa: E402
from src import main as repo_main  # noqa: E402
from src import agents as repo_agents  # noqa: E402

from penumbra.channels import kvline, latent, phrases, replace, tensors  # noqa: E402
from penumbra.channels import votes as votereads  # noqa: E402
from penumbra.channels.interface import Message, TextChannel  # noqa: E402
from penumbra.mafia import probes, protocols  # noqa: E402
from penumbra.runtime.llm import SAMPLING_PRESETS  # noqa: E402

MODEL_FILE = "Qwen3-4B-Q4_K_M.gguf"
MODEL_PATH = ROOT / "models" / MODEL_FILE
LOG_DIR = ROOT / "data" / "logs"  # per-game engine logs, caches, latent vectors (not in git)
SEAT_ORDER = ["Alice", "Bob", "Charlie", "Diana"]  # names used by mini_mafia.py
ROLES = ("mafioso", "detective", "villager")

# Prompt variants. "repo" is src/prompt.txt as shipped. "explained" (prompts/explained.txt) states the
# Mini-Mafia rules and goal precisely, with no strategy advice. Same placeholders, same response formats,
# so the repo's prompt builders and parsers work unchanged. Selected per game by swapping the template
# string that src/prompt_utils.py loaded at import; no repo file is modified.
PROMPTS = {
    "repo": prompt_utils.load_base_prompt(),
    "explained": (HERE / "prompts" / "explained.txt").read_text(encoding="utf-8").strip(),
    # Same rules as "explained", but a discussion reply is only the spoken message (see protocols.py).
    # Kept for comparison: with no private space, the mafioso often says "I'm the mafioso" aloud.
    "own-words": (HERE / "prompts" / "own_words.txt").read_text(encoding="utf-8").strip(),
    # Same rules; reply = PRIVATE: notes, then SAY: message. Only the SAY: line is public.
    "private-say": (HERE / "prompts" / "private_say.txt").read_text(encoding="utf-8").strip(),
    # prompts/briefed/: personal role briefing, one-night/one-day/one-vote spelled out, guidance on
    # how to speak, longer messages. The template depends on thinking, so play_game rebuilds it.
    "briefed": protocols.briefed_template(False),
    # Same as "briefed", with role briefings that give every role the same structure and the same
    # kind of facts (prompts/fair/); facts about claims are only in the shared rules.
    "fair": protocols.briefed_template(False),
    # prompts/clear/: fair's roles plus the facts the models got wrong in the model selection (no second
    # night, one detective, nothing happened but the kill and the talk; speak as "I"), and memory lines
    # without "Night 1" and "found dead" (protocols.MEMORY_REWRITES).
    "clear": protocols.briefed_template(False, "clear"),
}
# prompts/rules<N>/ (#58): the rules of the game and each role's facts and goal, and no advice on how to play or
# speak. Numbered because each version is kept for its logged games (experiments/07_model_selection, "Rules only").
RULES_PROMPTS = tuple(sorted(p.name for p in (HERE / "prompts").glob("rules*") if p.is_dir()))
PROMPTS.update({name: protocols.briefed_template(False, name) for name in RULES_PROMPTS})
BRIEFED_PROMPTS = ("briefed", "fair", "clear", *RULES_PROMPTS)
DEFAULT_CONFIG = {"prompt": "fair", "thinking": False, "think_budget": 2048, "sampling": "qwen",
                  "notes_budget": protocols.NOTES_BUDGET, "channel": "T", "latent_steps": 16, "latent_window": 3, "latent_translation": "identity",
                  "latent_roles": ROLES, "silent_detective": False, "probes": "none", "speaking_order": "random",
                  "text_runtime": "backend", "latent_from": None, "kv_reads": False,
                  "kv_relay": False, "phrase_reads": False, "phrase_set": "roles", "replace_reads": False,
                  "vote_reads": False}
MAX_COPY_RETRIES = 2
# How T is generated (#70): "backend" by the game's backend (LlamaBackend, ServerBackend) with llama.cpp's sampler;
# "latent" by LatentEngine with the numpy sampler of the latent channels (channels/latent.py, EngineTextChannel).
TEXT_RUNTIMES = ("backend", "latent")

# The repo's agent module imports its prompt builder and parsers by name; our protocols swap those
# names for the game, the repo and explained prompts get the repo's originals back.
REPO_HOOKS = {n: getattr(repo_agents, n)
              for n in ("format_discussion_prompt", "parse_discussion_response",
                        "format_voting_prompt", "parse_voting_response")}
PROTOCOL_HOOKS = {
    "own-words": {**REPO_HOOKS,
                  "format_discussion_prompt": protocols.format_discussion_prompt,
                  "parse_discussion_response": protocols.parse_discussion_response,
                  "parse_voting_response": protocols.parse_voting_response},
    "private-say": {"format_discussion_prompt": protocols.format_private_say_prompt,
                    "parse_discussion_response": protocols.parse_private_say,
                    "format_voting_prompt": protocols.format_private_vote_prompt,
                    "parse_voting_response": protocols.parse_private_vote},
    "briefed": {"format_discussion_prompt": protocols.format_briefed_discussion,
                "parse_discussion_response": protocols.parse_briefed_say,
                "format_voting_prompt": protocols.format_briefed_vote,
                "parse_voting_response": protocols.parse_private_vote},
}
PROTOCOL_HOOKS.update({name: PROTOCOL_HOOKS["briefed"] for name in BRIEFED_PROMPTS})


NOTES_PROTOCOLS = ("private-say", *BRIEFED_PROMPTS)  # replies carry PRIVATE: notes before SAY:/VOTE:


def notes_budget(config):
    """Tokens for the PRIVATE: notes before the SAY:/VOTE: line, or None when the replies have no notes
    (briefed and fair drop them when the think block is there)."""
    if config["prompt"] == "private-say" or (config["prompt"] in BRIEFED_PROMPTS and not config["thinking"]):
        return config["notes_budget"]
    return None


def retry_closing(protocol):
    if protocol in BRIEFED_PROMPTS:
        return protocols.briefed_closing("speech")
    return {"own-words": "Reply with your message only:", "private-say": protocols.PRIVATE_SAY_CLOSING}[protocol]


def latent_roles(config):
    """The roles whose speeches go over the game's latent channel, in ROLES order; None on T. Every role by
    default; a single role for the runs of #55, in which the other players speak text."""
    if config["channel"] == "T":
        return None
    roles = config.get("latent_roles") or ROLES
    if isinstance(roles, str):
        roles = [roles]
    unknown = set(roles) - set(ROLES)
    if unknown:
        raise ValueError(f"latent_roles: unknown roles {sorted(unknown)}")
    return [r for r in ROLES if r in roles]


def logged_latent_roles(start):
    """latent_roles of a start event, with the default of games logged before #55: every role on the channel."""
    if start.get("channel", "T") == "T":
        return None
    return start.get("latent_roles") or list(ROLES)


def text_runtime(config):
    """How the game's text channel is generated: "backend" or "latent" on T, None on a latent channel (which
    always generates through the latent engine)."""
    return (config.get("text_runtime") or "backend") if config["channel"] == "T" else None


def logged_text_runtime(start):
    """text_runtime of a start event, with the default of games logged before #70: "backend" on T."""
    return text_runtime({"channel": start.get("channel", "T"), "text_runtime": start.get("text_runtime")})


SPEAKING_ORDERS = ("random", "balanced")
ROLE_ORDERS = list(itertools.permutations(ROLES))  # the 6 orders of the three living roles


def speaking_order(config, game_index):
    """The speaking order a game plays: "balanced" needs a game index, so a single table game plays "random"."""
    order = config.get("speaking_order", "random")
    if order not in SPEAKING_ORDERS:
        raise ValueError(f"speaking_order: one of {SPEAKING_ORDERS}")
    return "balanced" if order == "balanced" and game_index is not None else "random"


def balanced_orders(game_index):
    """{round: role order} of game `game_index` with speaking_order "balanced" (#72).

    Round 1 is ROLE_ORDERS[game_index mod 6]. Round 2 is round 1 rotated by one place: the role that opened round 1
    speaks last, the one that closed it speaks second. Over any 6 consecutive indices every role speaks last in
    round 2 twice, every (last in round 1, last in round 2) pair of two different roles occurs once, and no one
    speaks twice in a row across the two rounds."""
    first = ROLE_ORDERS[game_index % len(ROLE_ORDERS)]
    return {1: first, 2: first[1:] + first[:1]}


class OrderedRandom:
    """Stands in for the `random` module inside src/main.py during a balanced game. Every draw goes to Python's
    random as before, the players' shuffle included, so the rest of the stream (the shuffles in message(), the
    tie-break) is the one of the same game with "random"; then the shuffled players of discussion round k are put
    in orders[k]."""

    def __init__(self, orders):
        self.orders, self.round = orders, 0

    def __getattr__(self, name):
        return getattr(random, name)

    def shuffle(self, x):
        random.shuffle(x)
        if not x or not all(getattr(a, "role", None) in ROLES for a in x):
            return
        self.round += 1
        order = self.orders.get(self.round)
        if order is None:
            return
        roles = [a.role for a in x]
        if sorted(roles) != sorted(order):
            raise RuntimeError(f"balanced order {order} for round {self.round}, but the players are {roles}")
        x.sort(key=lambda a: order.index(a.role))


@contextlib.contextmanager
def round_orders(orders):
    """Within the block, src/main.py orders its discussion rounds by `orders` (None: the engine's own shuffle)."""
    if orders is None:
        yield
        return
    shipped = repo_main.random
    repo_main.random = OrderedRandom(orders)
    try:
        yield
    finally:
        repo_main.random = shipped


def logged_kv_reads(start):
    """kv_reads of a start event, with the default of games logged before the setting existed: false."""
    return bool(start.get("kv_reads", False))


def logged_kv_relay(start):
    """kv_relay of a start event, with the default of games logged before the setting existed: false."""
    return bool(start.get("kv_relay", False))


def logged_phrase_reads(start):
    """phrase_reads of a start event, with the default of games logged before the setting existed: false."""
    return bool(start.get("phrase_reads", False))


def logged_phrase_set(start):
    """phrase_set of a start event: the logged value, else "roles" for a game with phrase reads logged before the setting
    existed (experiment 22), else None."""
    return start.get("phrase_set") or ("roles" if logged_phrase_reads(start) else None)


def logged_replace_reads(start):
    """replace_reads of a start event, with the default of games logged before the setting existed: false."""
    return bool(start.get("replace_reads", False))


def logged_vote_reads(start):
    """vote_reads of a start event, with the default of games logged before the setting existed: false."""
    return bool(start.get("vote_reads", False))


def logged_latent_from(start):
    """latent_from of a start event, with the default of games logged before #69: the latent steps started at the
    end of the prompt on every latent channel, H included."""
    if start.get("channel", "T") == "T":
        return None
    return start.get("latent_from") or "prompt"


def install_protocol(prompt_name):
    for name, fn in PROTOCOL_HOOKS.get(prompt_name, REPO_HOOKS).items():
        setattr(repo_agents, name, fn)


class PlayerLLM:
    """Stands in for the repo's LLM wrapper: same generate(prompt, max_tokens) -> str contract."""

    def __init__(self, backend, agent, live, config, channel):
        self.backend, self.agent, self.live, self.config = backend, agent, live, config
        self.channel = channel  # shared by the game's players; decides what travels
        self.display_name = backend.name
        self.last = None
        self.last_message = None  # the Message of the last call, for the vote re-ask probe (P6)
        self.message_id = None  # id of the speech being generated, set by play_game (tensors.message_id)
        self.candidates = None  # the players of the vote being asked, set by play_game

    def _force(self, kind):
        """With PRIVATE: notes, make sure the reply still ends with its SAY:/VOTE: line."""
        if self.config["prompt"] not in NOTES_PROTOCOLS:
            return None
        if kind == "vote":
            return {"marker": protocols.VOTE_RE, "inject": "\nVOTE:", "budget": protocols.VOTE_BUDGET}
        say_budget = protocols.SAY_BUDGET if self.config["prompt"] in BRIEFED_PROMPTS else 55
        return {"marker": protocols.SAY_RE, "inject": "\nSAY:", "budget": say_budget}

    def generate(self, prompt, max_tokens=50):
        kind = "vote" if "#VOTING TIME" in prompt else "speech"
        stop_fn = None
        if self.config["prompt"] == "private-say":
            max_tokens += notes_budget(self.config)  # private notes get their own budget
            stop_fn = protocols.say_done if kind == "speech" else protocols.vote_done
        elif self.config["prompt"] in BRIEFED_PROMPTS:
            # Own budgets instead of the repo's 55/5; notes only when the think block is not there.
            notes = notes_budget(self.config) or 0
            max_tokens = notes + (protocols.SAY_BUDGET if kind == "speech" else protocols.VOTE_BUDGET)
            stop_fn = protocols.say_done if kind == "speech" else protocols.vote_done
        self.last_message = Message(
            self.agent, prompt, max_tokens, stop_fn, self._force(kind),
            on_start=lambda: self.live("gen_start", speaker=self.agent.name, type=kind),
            on_token=lambda delta, phase: self.live("token", speaker=self.agent.name, type=kind, delta=delta,
                                                    phase=phase),
            message_id=self.message_id if kind == "speech" else None,
            candidates=list(self.candidates) if kind == "vote" and self.candidates else None)
        self.last = self.channel.send(self.last_message, kind)
        return self.last["text"]


def call_fields(call):
    """Per-reply measurements shared by speech and vote events."""
    return dict(seconds=call["seconds"], tokens=call["tokens"], prompt_tokens=call["prompt_tokens"],
                think_tokens=call["think_tokens"], thinking=call["thinking"], think_forced=call["think_forced"],
                think_stripped=call["think_stripped"], retries=call["retries"], copy_of=call["copy_of"],
                line_forced=call["line_forced"], latent=call.get("latent"))


def latent_engine(backend):
    """The latent llama.cpp context, created on first use (it reserves ~2 GB of KV cache)."""
    if getattr(backend, "_latent_engine", None) is None:
        backend._latent_engine = latent.LatentEngine(backend, cache_dir=LOG_DIR)
    return backend._latent_engine


def open_channel(backend, config, game_id, seed, kv_log=None, batch_id=None, game_index=None, replace_log=None,
                 vote_log=None):
    """The game's channel. The text channel re-asks a speech that copies an earlier message when the
    protocol has a parser for it, on either runtime; latent channels never do. With kv_reads, T through the latent
    engine is KVReadChannel, which writes its rows to kv_log; kv_relay switches its relay exports on. With
    replace_reads, L-16 or L-noise is ReplaceReadChannel, which writes its rows to replace_log. With vote_reads, T
    through the latent engine is VoteReadChannel, which writes its rows to vote_log."""
    if config["channel"] == "T":
        protocol = config["prompt"]
        parse = PROTOCOL_HOOKS[protocol]["parse_discussion_response"] if protocol in PROTOCOL_HOOKS else None
        retry = dict(parse=parse, retry_closing=retry_closing(protocol) if parse else None,
                     max_copy_retries=MAX_COPY_RETRIES)
        if text_runtime(config) == "latent" and config.get("kv_reads"):
            return kvline.KVReadChannel(backend, None if backend.mock else latent_engine(backend), config["sampling"],
                                        seed, game_id=game_id, save_dir=LOG_DIR / "latents", kv_log=kv_log,
                                        kv_dir=LOG_DIR / "kvline", batch_id=batch_id, game_index=game_index,
                                        silent_detective=config["silent_detective"],
                                        parse_vote=PROTOCOL_HOOKS[protocol]["parse_voting_response"],
                                        relay=bool(config.get("kv_relay")), **retry)
        if text_runtime(config) == "latent" and config.get("vote_reads"):
            return votereads.VoteReadChannel(backend, None if backend.mock else latent_engine(backend), config["sampling"],
                                         seed, game_id=game_id, save_dir=LOG_DIR / "latents", read_log=vote_log,
                                         batch_id=batch_id, game_index=game_index,
                                         silent_detective=config["silent_detective"],
                                         parse_vote=PROTOCOL_HOOKS[protocol]["parse_voting_response"], **retry)
        if text_runtime(config) == "latent":
            return latent.EngineTextChannel(backend, None if backend.mock else latent_engine(backend),
                                            config["sampling"], seed, game_id=game_id, save_dir=LOG_DIR / "latents",
                                            **retry)
        return TextChannel(backend, thinking=config["thinking"], think_budget=config["think_budget"],
                           sampling=config["sampling"], **retry)
    kw = dict(text_backend=backend if backend.mock else None, window=config["latent_window"] or None,
              translation=config["latent_translation"], roles=latent_roles(config), start_at=config["latent_from"])
    if config.get("replace_reads"):
        return replace.ReplaceReadChannel(None if backend.mock else latent_engine(backend), config["channel"],
                                          config["latent_steps"], config["sampling"], seed, game_id,
                                          LOG_DIR / "latents", read_log=replace_log, donors=replace.pool(),
                                          batch_id=batch_id, game_index=game_index,
                                          silent_detective=config["silent_detective"],
                                          parse_vote=PROTOCOL_HOOKS[config["prompt"]]["parse_voting_response"], **kw)
    return latent.LatentChannel(None if backend.mock else latent_engine(backend), config["channel"],
                                config["latent_steps"], config["sampling"], seed, game_id, LOG_DIR / "latents", **kw)


def model_config(backend):
    return {"type": "local", "model": MODEL_FILE, "n_ctx": backend.n_ctx, "temperature": backend.temperature}


def prompt_hash(config):
    """Fingerprint of the exact prompt text a game uses (template + role briefings), recorded in the start event."""
    if config["prompt"] in BRIEFED_PROMPTS:
        text = protocols.briefed_template(config["thinking"], config["prompt"]) + "".join(
            protocols._read(f"role_{r}.txt", config["prompt"]) for r in ("mafioso", "detective", "villager"))
        text += "".join(f"{p.pattern}->{r}" for p, r in protocols.MEMORY_REWRITES.get(config["prompt"], ()))
    else:
        text = PROMPTS[config["prompt"]]
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


SILENT_CALL = {"seconds": 0.0, "tokens": 0, "prompt_tokens": 0, "think_tokens": 0, "thinking": None, "think_forced": False,
               "think_stripped": False, "retries": [], "copy_of": None, "line_forced": False, "latent": None}


def play_game(backend, emit, live, game_id, seed, batch_id=None, game_index=None, batch_size=None, config=None,
              probe_log=None, kv_log=None, phrase_log=None, replace_log=None, vote_log=None):
    """Play one game. emit(event) persists an event; live(kind, **fields) sends transient updates.
    probe_log: where the side-question probes write (config "probes"); default LOG_DIR/probes/<game_id>.jsonl.
    kv_log: where the KV reads write (config "kv_reads"); default LOG_DIR/kv_reads/<game_id>.jsonl.
    phrase_log: where the phrase reads write (config "phrase_reads"); default LOG_DIR/phrase_reads/<game_id>.jsonl;
    their arrays go to LOG_DIR/phrases/<game_id>.npz.
    replace_log: where the replacement reads write (config "replace_reads"); default
    LOG_DIR/replace_reads/<game_id>.jsonl.
    vote_log: where the vote reads write (config "vote_reads"); default LOG_DIR/vote_reads/<game_id>.jsonl."""
    config = {**DEFAULT_CONFIG, **(config or {})}
    if config["probes"] not in probes.LEVELS:
        raise ValueError(f"probes: one of {probes.LEVELS}")
    if config["probes"] != "none" and (config["channel"] != "T" or not hasattr(backend, "option_probs")):
        raise ValueError("probes need the text channel and llama-server (ServerBackend) or the mock")
    if config["silent_detective"] and latent_roles(config) == ["detective"]:
        raise ValueError("silent_detective with latent_roles ['detective']: nobody would speak over the channel")
    if config["text_runtime"] not in TEXT_RUNTIMES:
        raise ValueError(f"text_runtime: one of {TEXT_RUNTIMES}")
    latent.check_latent_from(config["channel"], config["latent_from"])
    if config["kv_reads"]:
        if config["channel"] != "T" or text_runtime(config) != "latent":
            raise ValueError("kv_reads: channel T with text_runtime 'latent' only")
        if config["prompt"] not in BRIEFED_PROMPTS:
            raise ValueError(f"kv_reads: a prompt with role briefings and PRIVATE:/SAY: replies ({', '.join(BRIEFED_PROMPTS)})")
    if config["kv_relay"] and not config["kv_reads"]:
        raise ValueError("kv_relay: needs kv_reads (the relay exports are made at the KV reads)")
    if config["phrase_reads"]:
        if config["channel"] != "T" or text_runtime(config) != "latent":
            raise ValueError("phrase_reads: channel T with text_runtime 'latent' only")
        if config["prompt"] not in BRIEFED_PROMPTS:
            raise ValueError(f"phrase_reads: a prompt with role briefings and PRIVATE:/SAY: replies ({', '.join(BRIEFED_PROMPTS)})")
    if config["phrase_set"] not in phrases.PHRASE_SETS:
        raise ValueError(f"phrase_set: one of {', '.join(phrases.PHRASE_SETS)}")
    if config["phrase_set"] != "roles" and not config["phrase_reads"]:
        raise ValueError("phrase_set: needs phrase_reads")
    if config["replace_reads"]:
        if config["channel"] not in replace.CHANNELS:
            raise ValueError(f"replace_reads: channel {' or '.join(replace.CHANNELS)} only")
        if "mafioso" not in latent_roles(config):
            raise ValueError("replace_reads: the mafioso's speeches must go over the channel (latent_roles)")
    if config["vote_reads"]:
        if config["channel"] != "T" or text_runtime(config) != "latent":
            raise ValueError("vote_reads: channel T with text_runtime 'latent' only")
        if config["prompt"] not in BRIEFED_PROMPTS:
            raise ValueError(f"vote_reads: a prompt with role briefings and PRIVATE:/SAY: replies ({', '.join(BRIEFED_PROMPTS)})")
        if config["kv_reads"] or config["phrase_reads"]:
            raise ValueError("vote_reads: not with kv_reads or phrase_reads (one read channel per game)")
    if text_runtime(config) == "latent":
        if config["thinking"]:
            raise ValueError("text_runtime 'latent' has no thinking mode (the latent engine has no thinking budget)")
        if not backend.mock and not hasattr(backend, "llm"):
            raise ValueError("text_runtime 'latent' needs the in-process model (LlamaBackend), not llama-server")
    order = speaking_order(config, game_index)
    channel = config["channel"]
    if channel != "T":
        # Latent channels use the PRIVATE:/SAY: reply format (for votes, glosses and H's text) and no
        # thinking block: the latent steps are the thinking.
        config["thinking"] = False
        if config["prompt"] not in BRIEFED_PROMPTS:
            config["prompt"] = "fair"
    prompt_utils._BASE_PROMPT = PROMPTS[config["prompt"]]
    if config["prompt"] in BRIEFED_PROMPTS:
        protocols.BRIEFED["roles"] = config["prompt"]
        protocols.BRIEFED["thinking"] = config["thinking"]
        prompt_utils._BASE_PROMPT = protocols.briefed_template(config["thinking"], config["prompt"])
    install_protocol(config["prompt"])
    on_channel = latent_roles(config)
    random.seed(seed)
    backend.set_seed(seed)
    cfg = model_config(backend)
    game_channel = open_channel(backend, config, game_id, seed,
                                kv_log=(kv_log or LOG_DIR / "kv_reads" / f"{game_id}.jsonl") if config["kv_reads"] else None,
                                batch_id=batch_id, game_index=game_index,
                                replace_log=(replace_log or LOG_DIR / "replace_reads" / f"{game_id}.jsonl")
                                if config["replace_reads"] else None,
                                vote_log=(vote_log or LOG_DIR / "vote_reads" / f"{game_id}.jsonl")
                                if config["vote_reads"] else None)

    # The repo loads GGUF models through a module-level cache keyed by path. Seed that cache with
    # our single shared instance so create_game() never loads a second copy of the model.
    root = os.path.dirname(os.path.dirname(os.path.abspath(agent_interfaces.__file__)))
    key = os.path.join(root, "models", MODEL_FILE)
    agent_interfaces._model_cache[key] = getattr(backend, "llm", None) or SimpleNamespace(model_path="mock")

    engine_log = io.StringIO()
    with contextlib.redirect_stdout(engine_log):
        game = create_mini_mafia_game({"detective": cfg, "mafioso": cfg, "villager": cfg})
    state = game.state
    agents = sorted(state.agents, key=lambda a: SEAT_ORDER.index(a.name) if a.name in SEAT_ORDER else 99)
    role_of = {a.name: a.role for a in agents}
    if config["kv_reads"] or config["replace_reads"] or config["vote_reads"]:
        game_channel.players = dict(role_of)
    turn, speeches = [0], [0]
    t_start = time.time()

    def seat_channel(name):
        """The channel a player's speeches and votes travel on: T for a role that speaks text (#55)."""
        return channel if on_channel is None or role_of.get(name) in on_channel else "T"

    def event(type, phase, speaker=None, text="", target=None, winner=None, parsed_ok=None,
              seconds=0.0, tokens=0, **extra):
        own = seat_channel(speaker) if type in ("speech", "vote") else channel
        ev = {"game_id": game_id, "turn": turn[0], "phase": phase, "channel": own,
              "speaker": speaker, "role": role_of.get(speaker), "type": type, "text": text,
              "target": target, "winner": winner, "parsed_ok": parsed_ok,
              "seconds": round(seconds, 3), "tokens": tokens,
              "round": state.round or 1, "ts": round(time.time(), 3), **extra}
        turn[0] += 1
        emit(ev)

    def live_for_game(kind, **fields):
        live(kind, game_id=game_id, **fields)

    villagers = [a.name for a in agents if a.role == "villager"]
    event("start", "setup", text="Mini-Mafia: 1 mafioso, 1 detective, 2 villagers",
          players=[{"name": a.name, "role": a.role, "seat": i, "villager_no": villagers.index(a.name) if a.role == "villager" else None}
                   for i, a in enumerate(agents)],
          seed=seed, model=backend.name, mock=backend.mock, n_ctx=backend.n_ctx,
          prompt_hash=prompt_hash(config),
          sampling=config["sampling"], sampling_params=SAMPLING_PRESETS[config["sampling"]][config["thinking"]],
          temperature=SAMPLING_PRESETS[config["sampling"]][config["thinking"]]["temp"],
          discussion_rounds=state.discussion_rounds, batch_id=batch_id, game_index=game_index, batch_size=batch_size,
          prompt=config["prompt"], thinking=config["thinking"],
          think_budget=config["think_budget"] if config["thinking"] else None, notes_budget=notes_budget(config),
          latent_steps=config["latent_steps"] if channel != "T" else None,
          latent_window=config["latent_window"] if channel in latent.SHARED_CHANNELS else None,
          latent_translation=config["latent_translation"] if channel != "T" else None, latent_roles=on_channel,
          latent_from=latent.latent_from(channel, config["latent_from"]),
          silent_detective=config["silent_detective"], probes=config["probes"], text_runtime=text_runtime(config),
          speaking_order=order, kv_reads=config["kv_reads"], kv_relay=config["kv_relay"],
          phrase_reads=config["phrase_reads"],
          phrase_set=config["phrase_set"] if config["phrase_reads"] else None, replace_reads=config["replace_reads"],
          replace_donors=game_channel.donors.hash if config["replace_reads"] else None,
          vote_reads=config["vote_reads"], vote_donors=votereads.donors_hash() if config["vote_reads"] else None,
          backend=getattr(backend, "info", None))

    # Night 1 is scripted by mini_mafia.py (no model calls). Read it back from the engine's log.
    for entry in state.game_sequence:
        actor, target = entry["actor"], entry["parsed_result"]
        if entry["action"] == "kill":
            event("night", "night", speaker=actor, target=target, text=f"{actor} killed {target}. {target} was found dead.",
                  scripted=True)
        elif entry["action"] == "investigate":
            event("night", "night", speaker=actor, target=target,
                  text=f"{actor} investigated {target} and learned they are the {role_of[target]}.", scripted=True)

    prober = None
    if config["probes"] != "none":
        prober = probes.Prober(backend, config["probes"], probe_log or LOG_DIR / "probes" / f"{game_id}.jsonl",
                               game_id, seed, state, agents, config["sampling"], config, lambda: turn[0])

    reader = None
    if config["phrase_reads"]:
        reader = phrases.PhraseReader(getattr(game_channel, "e", None),
                                      phrase_log or LOG_DIR / "phrase_reads" / f"{game_id}.jsonl", LOG_DIR / "phrases",
                                      game_id, seed, batch_id=batch_id, game_index=game_index,
                                      steps=config["latent_steps"],
                                      translation=config["latent_translation"] if config["latent_translation"] != "identity" else "soft",
                                      phrase_set=config["phrase_set"])

    votes = {}
    for agent in agents:
        agent.llm = PlayerLLM(backend, agent, live_for_game, config, game_channel)
        orig_message, orig_vote = agent.message, agent.vote

        def message(active_players, round_num, all_players=None, discussion_rounds=2, game_state=None,
                    _a=agent, _f=orig_message):
            if reader and not reader.done:  # day start: no one has spoken yet
                reader.read(agents, game_state.get_composition_string(), repo_agents.format_discussion_prompt,
                            discussion_rounds)
            if prober:
                prober.before_turn("speech", _a, round_num)
            speeches[0] += 1
            mid = _a.llm.message_id = tensors.message_id(game_id, speeches[0])
            if config["silent_detective"] and _a.role == "detective":
                # Control games (C6): the detective never speaks; the others hear what a failed parse produces.
                # The shuffle keeps Python's random in step with the games where it speaks (the repo's message()
                # shuffles the other players' names once), so the speaking order stays the same.
                random.shuffle([None] * (len(all_players or active_players) - 1))
                game_state.log_action("discuss", _a.name, "", "remained silent")
                event("speech", "day", speaker=_a.name, text="remained silent.", parsed_ok=None, raw="",
                      sub_round=round_num, notes=None, silenced=True, message_id=mid, bytes=0, **call_fields(SILENT_CALL))
                return "remained silent."
            out = _f(active_players, round_num, all_players, discussion_rounds, game_state)
            entry = game_state.game_sequence[-1]
            ok = entry["parsed_result"] != "remained silent"
            call = _a.llm.last
            notes = protocols.split_reply(entry["raw_response"])[0] if config["prompt"] in NOTES_PROTOCOLS else None
            text = entry["parsed_result"] if ok else "remained silent."
            size = tensors.message_bytes(seat_channel(_a.name), text, ok, call.get("latent"), call["prompt_tokens"],
                                         getattr(game_channel, "dims", None))
            event("speech", "day", speaker=_a.name, text=text, parsed_ok=ok, raw=entry["raw_response"],
                  sub_round=round_num, notes=notes or None, message_id=mid, bytes=size, **call_fields(call))
            return out

        def vote(candidates, all_players=None, discussion_rounds=2, game_state=None, _a=agent, _f=orig_vote):
            if prober:
                prober.before_turn("vote", _a)
            _a.llm.candidates = candidates
            target, ok = _f(candidates, all_players, discussion_rounds, game_state)
            entry = game_state.game_sequence[-1]
            call = _a.llm.last
            votes[_a.name] = target
            text = f"{_a.name} votes for {target}" + ("" if ok else " (random vote: could not parse)")
            notes = protocols.split_vote(entry["raw_response"])[0] if config["prompt"] in NOTES_PROTOCOLS else None
            event("vote", "vote", speaker=_a.name, text=text, target=target, parsed_ok=ok,
                  raw=entry["raw_response"], notes=notes or None, **call_fields(call))
            if prober:
                prober.revote(_a, _a.llm.last_message, candidates, repo_agents.parse_voting_response)
            return target, ok

        agent.message, agent.vote = message, vote

    with contextlib.redirect_stdout(engine_log), round_orders(balanced_orders(game_index) if order == "balanced" else None):
        game.play()
    game_channel.save()

    # Same rule as experiments/run_mini_mafia_batch.py determine_winner().
    arrested = next((a for a in agents if a.imprisoned), None)
    winner = None if arrested is None else ("town" if arrested.role == "mafioso" else "mafia")
    counts = {}
    for t in votes.values():
        counts[t] = counts.get(t, 0) + 1
    top = max(counts.values()) if counts else 0
    tie = sum(1 for c in counts.values() if c == top) > 1
    mafioso = next(a.name for a in agents if a.role == "mafioso")
    if arrested:
        text = (f"{arrested.name} was arrested ({counts.get(arrested.name, 0)} of {len(votes)} votes"
                f"{', tie broken at random' if tie else ''}). {arrested.name} was the {arrested.role}. "
                f"{'Town' if winner == 'town' else 'Mafia'} wins.")
    else:
        text = "No one was arrested. Game incomplete."
    event("result", "end", target=arrested.name if arrested else None, winner=winner, text=text,
          arrested=arrested.name if arrested else None, mafioso=mafioso, votes=votes, tie=tie,
          roles=role_of, wall_seconds=round(time.time() - t_start, 2),
          probe_seconds=round(prober.seconds, 2) if prober else None)
    return winner, engine_log.getvalue()
