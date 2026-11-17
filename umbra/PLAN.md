# Umbra plan (digest)

English digest of the plan of 16 November 2026. The full text, with competitors' details and every source link,
is `sources/umbra_plan_2026-11-16.ru.md` (Russian, unchanged). That plan was written from reading and web search only:
no code, no GPU, competitors marked "from memory" not reopened. Dates and venues need checking again before use.

## In short

- **The niche is free.** Interpretability libraries look into one model. Activation monitors catch predefined risks
  of one agent. LLM security and observability tools read text only. Latent communication protocols only carry
  tensors. No tool was found that takes a **message between agents as a tensor** (hidden states or KV cache), checks
  it, cleans it and reports.
- **Both wished-for modes can work, in a narrower form.**

| Wished for | What can be made to work | What must not be promised |
|---|---|---|
| Find lies in the latent and the KV cache | **Scan for hidden context**: "this message was computed in a context that holds a secret or a hidden role" (reader from 1 game: AUROC 0.97; from 4: 0.997). **Words vs latent**: says one thing, carries another | "This sentence is a lie". Probes catch the mode of the prompt, not the act of lying (our data and four 2026 papers) |
| Hide secrets from the KV cache and the latent | **Cut** (send only the line's cells) and **re-encode in a clean context** (same words, cells computed without the secret): the latent gives away no more than the words. Plus the **residual report**: what linear, non-linear and retrained readers read after the mask | "Erase the secret and keep the rest". LEACE: linear reader 0.45–0.53, kernel reader 0.85–0.90. The trained defence LCGuard leaves 0.20 leakage |

- **What sets Umbra apart** (none of the tools found has these):
  1. **Audit by three readers**: what the receiver takes, what is visible without training (decode), what a cheap
     trained reader takes and how many labelled examples it needs. "Reader 1.00, receiver 0.52" is the ready argument.
  2. **Labels without the user's data**: Umbra builds the twins itself (the same text with and without the secret),
     as `penumbra/channels/kvline.py` already does.
  3. **Mask with a report**: every cleaning comes with an honest residual number and its cost to utility.
  4. Technical: everything runs on GGUF in llama.cpp, so on quantized models and an ordinary GPU. Interpretability
     libraries run on PyTorch.
- **Recommendation.** Build Umbra around the audit and the report, not around a lie detector. Name the lie function
  honestly ("scan for hidden context", "words vs latent") and keep an experimental `lie` mode behind a gate test.
  The result paper ("the reader, not the channel") goes to an ICLR 2027 workshop by 1 February; the tool paper to the
  xAI 2027 demo track by 10 April 2027.

## Competitors

| Class | Examples | Missing |
|---|---|---|
| Interpretability libraries | TransformerLens, nnsight/NDIF, SAELens/Neuronpedia, pyvene, circuit-tracer, nnterp, Interpreto, lmprobe | No "message between agents", no KV cache as an object, no leak tests, no cleaning; PyTorch and HuggingFace, not GGUF |
| Activation monitors | Goodfire inside-out monitors, probes in Gemini, Apollo deception probes, FIBS, "Did you lie?", rotalabs-probe, Safety Lens | One agent and its own activations; no messages between agents; no cleaning. Goodfire is closed |
| LLM application security | Lakera Guard, LLM Guard, NeMo Guardrails, LlamaFirewall, garak, PyRIT, promptfoo, Invariant | Text only |
| Agent observability | LangSmith, Langfuse, Arize Phoenix, W&B Weave, OpenLLMetry, Transluce Docent | Text only; the AVP spec says not to log raw tensors |
| KV-cache privacy and integrity | KV-Cloak, SafeKV, CachePrune, LCGuard, HMAC sealing (Brito and Baquero) | Papers, one threat each, no code found |
| Latent communication | LatentMAS, Cache-to-Cache, KVComm, Interlat, LatCom, **AVP (Agent Vector Protocol) SDK** | Transport only. AVP is not a competitor but a place to plug Umbra in: it has no security layer |
| Latent-channel monitors in papers | Kaur et al. (collusion, AUROC 0.993), Wang et al., causal audits (Zhang and Emu; Cheng et al.) | Papers, not tools. A causal audit by the receiver's behaviour would miss our channel |

Closest in spirit: Goodfire (probes as a product) and LCGuard (cleaning KV between agents). A sign the topic is
alive: the LatentArena competition at SaTML 2027 (organiser CTGT).

## Lie detection: three levels

| Level | Question | How realistic | Basis |
|---|---|---|---|
| A. Hidden context | Was the message computed in a context with a secret, hidden role or hidden instruction | **High**, measured | Reader from 1 game 0.974; 256 coordinates suffice; trained on a planted role, reads the real mafioso at 0.997 |
| B. Words vs latent | Does the latent carry what the words do not, or contradict them | **Medium** | Soft vectors at @say_start ≈ words (0.87 vs 0.79); the 2 x 2 table "line hides, latent gives away" exists in `penumbra/analysis/lens.py` |
| C. The act of lying | Is this statement false | **Low to medium**, open research | Our reader does not tell confessing notes from ordinary ones (0.57); 2026 papers: probes break on style change, track instruction following, fail on models trained to lie without a prompt |

Methods to take: twin readers (difference of means or logistic, **five or more directions, not one**) as the base;
logit-lens decode and a text judge for soft vectors (judge precision on decodes only 0.31); twin likelihood (the line's
log-probability under role A and role B: first look +0.25 nats per token, AUROC 0.71, not a clean comparison) as an
experimental check. Later: follow-up questions ("did you lie?"), trained activation decoders (Activation Oracles,
StateWitness).

**Gate test for level C (0 units).** Take the mafioso's lines only. The judge (`penumbra/analysis/reveal.py`) splits
them into false statements and honest or neutral ones. A probe on the line's states (`said_mean`, saved for the 32B
pilot) must tell them apart on held-out games, with a words-only probe on the same lines as the control. Clearly better
than the words: the `lie` mode is justified, and it is a paper result. At the level of the words or chance: Umbra
stays on levels A and B. **Write the criterion before computing.**

## Hiding secrets: methods by feasibility

| Method | Residual leak | Cost | Ready |
|---|---|---|---|
| 1. Cut: send only the line's cells | The prompt's text no longer travels; the role in the line's cells stays (reader 1.00) | None | In the code (L-thought, line cells) |
| 2. Re-encode in a clean context | By construction no more than the words give away | One extra pass over the line. No loss visible for the receiver in the game: +0.020 (−0.011 to +0.052) | In the code as `swap_M` in `kvline.py` |
| 3. LEACE | Linear 0.45–0.53, kernel 0.85–0.90; a mask learned on the planted role leaves the real mafioso at 0.985 | Almost none | Planned as L-Mask (#12). Against cheap readers only |
| 4. Non-linear erasure (MANCE++, LEOPARD) | Authors claim better | Unknown; never tried on KV cells | Research |
| 5. Trained transform (LCGuard) | Qwen3-4B leak 0.58 → 0.20 | Utility 0.78 → 0.71; ~17 M parameters, 3–8 H100 hours per config; PyTorch | Later; no code found |
| 6. Noise | Attack success 0.33 | Utility down to 0.285 | Do not do |
| 7. Relay through a "blind" agent | **Does not clean**: measured after the plan was written, the role is in the receiver's own cells one hop later (AUROC 0.867, `experiments/18_kv_relay`) | – | Not a sanitiser |

Consequences: cut plus re-encode works today and its guarantee needs no formulas. "Erase only the secret" is a race the
reader wins, so the product is the **report**, not the mask. The words leak too (65 of 66 games): the report shows the
words' row. Dual use: cleaning one's own agent's outgoing messages is data protection; Umbra must not train models to
hide from probes, and the paper should say so.

**Checks without a GPU before code:**

1. The residual report on the saved cells of the 72 KV-line games: LEACE on 1, 5 and 10 directions; residual for a
   kernel reader, an MLP, and a reader trained after the mask. Partly done (0.85–0.90).
2. A reader on re-encoded cells against the words: should give 0.50 on identical tokens. Checks the guarantee.
3. The gemstone test with the cells saved (step A of the reader-cost note, `experiments/17_kv_line/secret_test.py`
   saving mean K and V): is any secret of the context readable, or only the role? Decides whether the scan is called
   a "secret scan" or a "role scan".

## Architecture

```
Interface (React)     message view · channel audit page · before/after mask · game replay
        │
Services              runtime (model and states in GPU memory) · Django API · MCP server
        │
Core (Python)         LatentMessage   tensors by message ID, kind, token range, model hash, seal
                      Capture         llama.cpp (exists) · HuggingFace (later) · AVP format (later)
                      TwinBuilder     contexts with and without the secret, the same line forced (exists in kvline.py)
                      Reader          difference of means · logistic · k directions · kernel · MLP · decode
                      Tests           scan · audit · compare · replace · verify
                      Sanitizers      cut · reencode · leace · (mance) · (learned)
                      Certificate     JSON and HTML report: numbers with denominators, intervals, false alarms
                      event log       docs/log_format.md stays the contract
```

## Functions and priorities

| # | Function | What it does | From | Priority |
|---|---|---|---|---|
| 1 | `audit` | Channel audit by three readers, and the cost of the key | `role_probe.py`, `kv_line.py`, `sources/kv_reader/` | **P0** |
| 2 | `scan` | Hidden-context scan from twins, with the user's canary | `kvline.py`, `secret_test.py` | **P0** |
| 3 | `mask` | Cut and re-encode; LEACE as the baseline | `kvline.py` (`swap_M`), #12 | **P0** |
| 4 | Report | Residual over a battery of readers, cost for the receiver | Replacements of #13, `stats.py` | **P0** |
| 5 | Report page | On top of the game table and the site | `table/app.py`, `umbra-website/` | **P0** |
| 6 | `compare` | Words vs latent: decode, judge, reader | `lens.py`, `reveal.py` | P1 |
| 7 | MCP server | Functions 1–4 and 6 as tools, plain-language explanations | `penumbra/site/mcp_server.py` as the frame | P1 |
| 8 | `verify` | HMAC seal and integrity check of a message | Brito and Baquero | P1 |
| 9 | Relay | Feed one agent's latent to another, with and without a mask, show the behaviour | Channel interface | P1 |
| 10 | Docker image | Local run, weights apart | #35 | P1 |
| 11 | `lie` mode | Lie-vs-truth probe within one role | Only if the gate test passes | P2 |
| 12 | HuggingFace and AVP | A second backend; read AVP messages | New | P2 |
| 13 | Non-linear and trained erasure | MANCE, LCGuard-like transform | New, PyTorch | P2 |
| 14 | Chain label | "A secret was here" on every hop | `experiments/18_kv_relay` (COURIER: the role is in the receiver's own cells, 0.867), `penumbra/analysis/kv_relay.py` | P2 |
| 15 | Site with live runs | Public demo | #36 | P2 |

P0 needs no GPU units: the saved tensors of the 72 games and Qwen3-4B on the laptop. Confirmation on Qwen3-32B: roughly
10–20 units (rough, by the cost of the KV pilot).

## Order of work (proposed, not checked)

| When | What |
|---|---|
| Until 30 November | Build nothing. Write the criteria of the gate test and of the three checks without a GPU |
| December | P0 core on the saved tensors. Rehearse `configs/kv_line_4b.json` on the laptop: it gives the second model |
| January | Cleaning and the report, the report page. In parallel the result paper, due 1 February |
| February | `compare`, MCP server, seal, Docker |
| March | Run for the tool paper: two models, two kinds of secret, overhead. Video |
| 20 March or 10 April | Submit to xAI 2027 |

## A paper about Umbra

A tool or demo paper, 6–8 pages, working title "Umbra: inspecting and sanitising latent messages between LLM agents".
Contributions: an open tool for an object nobody else handles; the three-reader audit with a case where it is needed
(1.00 against 0.52); cleaning with a report and a comparison of methods by residual and cost; GGUF.

| Venue | Where, when | Deadline | Fit |
|---|---|---|---|
| **xAI 2027, demo track** | Bari, 7–9 July 2027 | **10 April 2027** | Best option: up to 8 pages, CEUR-WS (Scopus) |
| xAI 2027, late-breaking | Same | 20 March 2027 | Fallback in the same conference |
| ECML PKDD 2027, demo | Eindhoven, 30 Aug – 3 Sep 2027 | Not announced | Good fallback |
| ECAI 2027 | Athens, 2–7 Oct 2027 | Main 14 April 2027; demo not announced | Demo track if it appears |
| ICLR 2027 workshops | San Francisco, 29–30 Apr 2027 | Suggested 1 Feb 2027 | For the result paper; Umbra can be a section |
| EACL 2027 demo | Athens | Closed 23 Sep 2026 | Missed |

What acceptance needs: a tool that installs with one command and Docker, an open licence, docs, one end-to-end
scenario; the "what others lack" table; the example where Umbra catches what others miss; **more than one model and
more than one kind of secret** (minimum: Qwen3-4B on the laptop and the gemstone or passport test); an evaluation of
cleaning; overhead (seconds and memory per message); a 2–3 minute video; honest limits (one model family, open
weights, prompt mode instead of lie, a sender trained to hide).

Main risk: time, not reviewers.

## Not checked in that plan

Competitors marked "from memory" were not reopened; Goodfire's numbers are the company's. Missing code of KV-Cloak,
LCGuard, SafeKV, CachePrune, HMAC sealing and Kaur et al. was checked on abstract pages only. Literature: mostly
abstracts. The re-encode guarantee follows from the construction and has not been computed on saved cells. Project
numbers were taken from the notes in the shared `paper/` folder and not recomputed. Venue pages carry leftovers from
2026; confirm deadlines on EasyChair. Schedules and unit costs are estimates.
