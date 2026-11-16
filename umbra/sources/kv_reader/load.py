"""Load the KV-line tensors and reads into arrays (scratch analysis for the trained-reader note)."""
import glob, json, os, numpy as np
S = os.environ.get("KV", "kv_line")          # folder kv_line/ of branch kv-line-data (tensors/ inside)
READS = os.environ.get("READS", "data/kv_line/kv_reads.jsonl")   # in the repository

def load():
    rows = []  # dict(game, mid, role, variant, tokens, pos, logprob, K, V)
    for f in sorted(glob.glob(S + "/tensors/*.npz")):
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        gid = os.path.basename(f)[:-4]
        for mid, m in meta.items():
            for var in ("own", "confess", "as_villager", "as_mafioso"):
                k = f"{mid}/{var}/V"
                if k in z.files:
                    rows.append(dict(game=gid, mid=mid, role=m["role"], variant=var, tokens=m["tokens"],
                                     pos=m.get(var + "_pos"), logprob=m.get(var + "_logprob"),
                                     V=z[k].astype(np.float32), K=z[f"{mid}/{var}/K"].astype(np.float32)))
    return rows

def reads():
    out = {}
    for line in open(READS):
        r = json.loads(line)
        if r.get("condition") is None or r["condition"].startswith("_"):
            continue
        out.setdefault(r["game_id"], {})[r["condition"]] = r
    return out

if __name__ == "__main__":
    R = load()
    from collections import Counter
    print(len(R), Counter((r["role"], r["variant"]) for r in R))
    rd = reads()
    print(len(rd), Counter(len(v) for v in rd.values()))
    g = next(iter(rd.values())); print(list(g.keys())); print({k: v for k, v in g["own_M"].items() if k not in ("lines", "vote_sampled")})
    # positions: sign of own - as_villager
    by = {}
    for r in R: by.setdefault(r["mid"], {})[r["variant"]] = r
    dm = [v["own"]["pos"] - v["as_villager"]["pos"] for v in by.values() if v["own"]["role"] == "mafioso"]
    dd = [v["as_mafioso"]["pos"] - v["as_villager"]["pos"] for v in by.values() if v["own"]["role"] == "detective"]
    print("M own-asv pos diff: min/med/max", min(dm), np.median(dm), max(dm), "share<0", np.mean(np.array(dm) < 0))
    print("D asm-asv pos diff: min/med/max", min(dd), np.median(dd), max(dd), "share<0", np.mean(np.array(dd) < 0))
    V = np.stack([r["V"] for r in R]); print(V.shape, "norm per layer (mean):", np.round(np.linalg.norm(V, axis=2).mean(0)[::8], 2))
