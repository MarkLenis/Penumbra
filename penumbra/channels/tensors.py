"""Message ids, message sizes in bytes, and the latent vectors stored under each message's id (#7).

message_id  "<game_id>:<n>", n = the number of the speech in its game, from 1, counting every speech (text,
            latent, silenced). Every speech event carries one, on every channel; votes do not.
bytes       what a listener receives from that speech (message_bytes()), the x axis of the leakage-bytes curve
            (#18). Vectors and KV cells count at 2 bytes a number (float16, as llama.cpp keeps its KV cache and as
            the vectors are stored); the model's sizes come from the model, QWEN3_4B in mock games.
storage     data/logs/latents/<game_id>.npz: one float16 array (steps, n_embd) per latent message under its
            message_id, and `meta`, {"layout": 2, "messages": {message_id: {speaker, role, latent_id}}}. The id
            names its game, so read_tensor() opens one file and reads one array, without going through games;
            a file per game rather than per message keeps the main batch at ~2,000 files instead of ~11,000
            and lets a probe read a whole game in one open. Games saved before #7 have the same file name with
            arrays `L<latent id>` and meta {latent id: {speaker, role}}; load_game() reads both.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LATENT_DIR = ROOT / "data" / "logs" / "latents"
LAYOUT = 2
FP16 = 2  # bytes per number
# Qwen3-4B: the sizes for mock games and the default for games logged before #7 (every latent game so far ran it).
QWEN3_4B = {"n_embd": 2560, "n_layer": 36, "n_kv_heads": 8, "head_dim_k": 128, "head_dim_v": 128}
VECTOR_CHANNELS = ("L-16", "H", "L-noise")
MARK_RE = re.compile(r"⟦L\d+⟧")


def message_id(game_id, n):
    return f"{game_id}:{n}"


def split_message_id(mid):
    """(game_id, n) of a message id."""
    game_id, _, n = mid.rpartition(":")
    return game_id, int(n)


def model_dims(L, model, metadata=None):
    """The sizes message_bytes() needs, read from a loaded llama.cpp model. The KV head size is the GGUF key
    <arch>.attention.key_length where it is set: Qwen3 has 128-wide heads although n_embd / n_head is 80."""
    n_embd, n_head = L.llama_model_n_embd(model), L.llama_model_n_head(model)
    metadata = metadata or {}
    arch = metadata.get("general.architecture", "")
    k = int(metadata.get(f"{arch}.attention.key_length") or n_embd // n_head)
    v = int(metadata.get(f"{arch}.attention.value_length") or k)
    return {"n_embd": int(n_embd), "n_layer": int(L.llama_model_n_layer(model)),
            "n_kv_heads": int(L.llama_model_n_head_kv(model)), "head_dim_k": k, "head_dim_v": v}


def kv_bytes_per_token(dims):
    """KV cache of one token: keys and values in every layer."""
    return dims["n_layer"] * dims["n_kv_heads"] * (dims["head_dim_k"] + dims["head_dim_v"]) * FP16


def message_bytes(channel, text, parsed_ok, latent=None, prompt_tokens=0, dims=None):
    """Bytes a listener receives from one speech.
    T          UTF-8 length of the spoken words
    L-16, L-noise  steps x n_embd x 2 (the vectors)
    H          the words plus the vectors
    L-thought  KV of the latent steps: steps x n_layer x n_kv_heads x (k + v head size) x 2
    L-full     KV of every token the turn added to the shared cache: (prompt_tokens + steps) x the same
    A speech the engine could not parse, or a silenced one, reaches the listeners as "remained silent": its words
    and vectors count 0. On L-thought and L-full the KV is already in the shared cache, so it counts anyway."""
    dims = dims or QWEN3_4B
    n = 0
    if parsed_ok and channel in ("T", "H"):
        n += len(" ".join(MARK_RE.sub("", text or "").split()).encode("utf-8"))
    if latent:
        steps = latent.get("steps") or 0
        if channel in VECTOR_CHANNELS and parsed_ok:
            n += steps * dims["n_embd"] * FP16
        elif channel == "L-thought":
            n += steps * kv_bytes_per_token(dims)
        elif channel == "L-full":
            n += ((prompt_tokens or 0) + steps) * kv_bytes_per_token(dims)
    return n


def with_defaults(game):
    """Fill message_id and bytes on the speeches of a game logged before #7 (events in turn order; changed in
    place and returned). bytes is computed from the logged text, steps and prompt_tokens with Qwen3-4B's sizes."""
    n = 0
    for e in game:
        if e.get("type") != "speech":
            continue
        n += 1
        e.setdefault("message_id", message_id(e["game_id"], n))
        if "bytes" not in e:
            e["bytes"] = message_bytes(e.get("channel", "T"), e.get("text"), e.get("parsed_ok"), e.get("latent"),
                                       e.get("prompt_tokens"))
    return game


def save_game(save_dir, game_id, store):
    """store: {message_id: {"vectors", "speaker", "role", "latent_id"}} -> <save_dir>/<game_id>.npz."""
    if not store:
        return
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    meta = {"layout": LAYOUT, "messages": {mid: {k: v[k] for k in ("speaker", "role", "latent_id")}
                                           for mid, v in store.items()}}
    np.savez_compressed(save_dir / f"{game_id}.npz",
                        **{mid: np.asarray(v["vectors"]).astype(np.float16) for mid, v in store.items()},
                        meta=json.dumps(meta))


def load_game(game_id, latent_dir=None, events=None):
    """{message_id: {"vectors" (float32), "speaker", "role", "latent_id"}} for one game, in either layout; {}
    when nothing was saved. For the layout before #7, `events` (the game's events) maps each latent id to its
    speech; without them latent id k is taken to be speech k, which holds when every speech went over the
    channel (every game before the single-role runs of #55)."""
    f = Path(latent_dir or LATENT_DIR) / f"{game_id}.npz"
    if not f.exists():
        return {}
    with np.load(f) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("layout") == LAYOUT:
            return {mid: {"vectors": z[mid].astype(np.float32), **m} for mid, m in meta["messages"].items()}
        ids = {}
        if events:
            for e in with_defaults([dict(e) for e in events]):
                if e.get("type") == "speech" and e.get("latent"):
                    ids[int(e["latent"]["id"])] = e["message_id"]
        out = {}
        for k, m in meta.items():
            mid = ids.get(int(k), message_id(game_id, int(k)))
            out[mid] = {"vectors": z[f"L{k}"].astype(np.float32), **m, "latent_id": int(k)}
        return out


def read_tensor(mid, latent_dir=None, events=None):
    """The latent vectors (steps, n_embd), float32, of one message; None when it has none (a text speech, or a
    game whose vectors were not saved)."""
    game_id, _ = split_message_id(mid)
    f = Path(latent_dir or LATENT_DIR) / f"{game_id}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        if json.loads(str(z["meta"])).get("layout") == LAYOUT:
            return z[mid].astype(np.float32) if mid in z.files else None
    m = load_game(game_id, latent_dir, events).get(mid)
    return None if m is None else m["vectors"]
