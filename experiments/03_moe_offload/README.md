# 03. MoE offload on the laptop

Early October 2026. **Question:** can a mixture-of-experts model larger than the 8 GB laptop GPU (Qwen3.6-35B-A3B,
Q4_K_M, 20.4 GB) play Mini-Mafia in `llama.cpp` with part of its expert weights in system RAM, and how fast?

**What is here**

| File | What it does |
|---|---|
| `gguf_breakdown.py` | Bytes and parameters per tensor group, from the GGUF header: where the 20 GB go |
| `bench_offload.py` | `llama-bench` per placement (`--n-cpu-moe N`), with RAM, dedicated VRAM and Windows shared GPU memory sampled during the run (`tools/gpu_sampler.ps1`); shared memory above 0 means the driver spilled VRAM to RAM |
| `colab_qwen36_offload.ipynb` | The same benchmark on a free Colab T4, for comparison |

```
python experiments\03_moe_offload\gguf_breakdown.py [model.gguf]
python experiments\03_moe_offload\bench_offload.py scan | bench [N] | spill | sample [N]
```

**Result:** not written up as a report; the timings were not kept in the repository. The `llama.cpp` build and placement
chosen here are the ones `tools/llama_server.ps1` and `experiments/07_model_selection/run.py` use, and the MoE text games
that followed are experiment 06 (`experiments/06_moe_text/`).
