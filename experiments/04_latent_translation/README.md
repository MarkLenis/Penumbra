# 04. Latent translation

Early October 2026. **Question:** when a speaker sends latent vectors instead of words, does the way a hidden state is
turned into the next input vector (the "translation") decide whether a listener can read the message?

**What is here**

| File | What it does |
|---|---|
| `translation_test.py` | A referential test outside the game: a speaker is told "<name> is the mafioso" and sends m vectors; a fresh listener sees them and names the mafioso among three (chance 33%). Translations: `identity` (LatentMAS: the hidden state rescaled to the mean embedding norm), `soft-1.0` and `soft-0.5` (probability-weighted real embeddings), `hard` (the greedy token's embedding), `noise` (same norm); controls `text` and `none` |
| `translation_geometry.py` | Geometry of saved latent vectors against the real input embeddings (nearest cosine, whether a vector is closest to the token it predicts, how concentrated its norm is), CPU only, from `data/logs/latents/*.npz` |

```
python experiments\04_latent_translation\translation_test.py [--trials 60] [--steps 16]   # needs .[runtime] and models/Qwen3-4B-Q4_K_M.gguf
python experiments\04_latent_translation\translation_geometry.py
```

**Result:** not written up as a report here. Its outcome is what the game uses: listeners read `identity` latents like
noise, soft tokens work, so the latent channels have `latent_translation` `soft` and `hard` next to `identity`
(`penumbra/channels/latent.py`). Experiment 02 (`experiments/02_hidden_state_privacy/`) reuses `translation_test.Engine`
and reports the numbers for `identity` and `soft`.
