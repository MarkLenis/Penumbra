# The explainer site

A static site that explains the Penumbra research, with one interactive figure per idea (#101). The design, the
scenes, the honesty rules and the build plan are in `docs/site_design.md`.

**State, 2026-11-15:** twelve pages are built: the intro, Penumbra (the research), Umbra (the product, to be done)
and one page per scene. The guide (a chatbot on a local model that answers, points, presses controls, compares and
leads tours) and an MCP server are in `penumbra/site/` (see "The guide and the MCP server" below). Not built: a
deploy workflow.

## Run it

```
cd umbra-website
npm install
npm run dev        # local server with reload, http://localhost:5173
npm run build      # type-check, then the static site in dist/
npm run preview    # serve dist/, http://localhost:4173
```

Needs Node 20 or newer. The built site works from any folder (`base: "./"`), so `dist/` can be served as it is.

## Pages

| Page | Scene |
|---|---|
| `index.html` | the intro: what the project is; the doors to Penumbra and Umbra |
| `penumbra.html` | the research: the opening, the four tours, and the nine scenes as blocks |
| `umbra.html` | the product: what it will be (to be done) |
| `umbra-audit.html` | Umbra's audit page (version 0.1): talks to `umbra serve` on this machine, or shows the recorded audit of the KV-line pilot |
| `umbra-app.html` | Umbra's app (version 0.1), the "Umbra Chain v2" design: runs as chains of places, the checks of each place, readers, reports; `umbra serve` or the recorded runs |
| `game.html` | 1. The game |
| `notebooks.html` | 2. Two notebooks |
| `model.html` | 3. Choosing the model |
| `prompt.html` | 4. Choosing the prompt |
| `channels.html` | 5. Words vs. thoughts |
| `first-games.html` | 6. The first latent games |
| `latent-lie.html` | 7. Does the latent lie? |
| `study.html` | 8. How the study is built |
| `limits.html` | 9. Limits, ethics, Umbra |

The html files differ only in `data-page` (which page `src/main.tsx` renders) and in the starting background.
To add a scene: add it to `src/scenes.ts`, to `scenes` in `src/content/en.json`, to `PAGES` in `vite.config.ts`,
copy an html file, and add the scene to `SCENES`, `states()` and `targets()` in `penumbra/site/tools.py`.

Figure state is kept in the URL hash, so a state has a link: `game.html#step=5` (the game at its sixth event),
`channels.html#ch=L-full&size=32b`, `model.html#ev=tries`.

## Umbra's audit page

`umbra-audit.html` is the web face of `umbra audit` (code in `src/umbra/`). Start the service, then open the page
from the dev server:

```
cd umbra && pip install -e . && umbra synthetic --out runs/syn && umbra serve --runs runs   # http://127.0.0.1:8765
cd umbra-website && npm run dev                                                           # http://localhost:5173/umbra-audit.html
```

The page lists the runs of the workspace, starts an audit (a background job on the service) and shows the report;
`#api=<address>` points it at another port. Without the service it shows `public/data/umbra/audit_kv_line.json`,
the audit of the KV-line pilot that `umbra audit` wrote (stamped as a record). The service answers pages on localhost
and 127.0.0.1 only, so the built site on another host shows the record.

## Umbra's app

`umbra-app.html` is Umbra's app, built from the "Umbra Chain v2" design of Claude Design (code in `src/umbra/app/`).
A run is a chain of places (sender, receiver, next message); a place has a status (reads, not read by this reader,
not checked; never "safe") and the strongest reader there. Under the chain are the checks of the picked place: Audit,
Scan, Decode, Compare, Lie (locked), and to protect it Mask, Relay, Verify. Beside the runs: Overview, Readers,
Reports, Connect, Settings, the message screen of an edge, and the ⌘K palette.

```
cd umbra && pip install -e . && umbra synthetic --out runs/syn && umbra serve --runs runs   # http://127.0.0.1:8765
cd umbra-website && npm run dev                                                           # http://localhost:5173/umbra-app.html
```

On Windows, `umbra-app.cmd [runs folder]` starts both and opens the page: `umbra serve` and the dev server (port
5173) each in a minimized window, reused when they already answer; closing the two windows stops them. The runs
folder defaults to `%UMBRA_RUNS%`, else `umbra-runs` next to the checkout.

With the service, the app lists its runs and reports and starts audit, scan and mask as background jobs (Run again,
Scan the chain, Run mask, New check); the address is in Settings or the hash (`#api=<address>`). Without it, the app
shows the recorded runs: `kv_line.json` and `certificates.json` (the KV-line pilot, written by `umbra demo` on branch
`umbra-demo`), `kv_relay.json` (the KV relay's report) and `latent_16.json` (the 32B pilot's L-16 soft cell, copied by
hand from Penumbra's reports, sources in the file); with the service, the KV relay's record is listed next to the
workspace's runs (it has no importer yet). Every tab runs on the service: Audit, Scan (with a canary: a planted
direction, the weakest the reader finds), Decode (every latent message as text, from the recorded lens), Compare
(the line against the decode), Mask, Relay (the villagers' votes with the latent, with noise and with words only, same
seeds), Verify (seal, then check every message); Import reads a Penumbra log's latent batches from the page. Lie stays
locked until its gate test passes. Code layout:
`model.ts` (runs and places from the reports), `data.ts` (service or record), `context.ts` (state in the hash),
`ui.tsx` and `chain.css` (the pieces and the tokens), `run/` (the chain and the tabs), `screens/`, `modals/`.

## The guide and the MCP server

The guide is a drawer at the bottom right of every page. It answers from the site's own data and lights up what
it talks about; it presses the pages' controls ("open the curtain", "send the message on L-full"), moves the reader
("open the study page"), compares ("compare L-16 soft and L-noise soft"), describes what is on screen ("what am I
looking at?"), leads the four tours ("walk me through the game"), and suggests what to ask when it cannot answer.
It runs on a local model, Qwen3-8B; plain requests are answered by code without it. The drawer appears only when
the guide is running. What it may say: `docs/site_design.md`, section 9.

Pointing works from any link: `first-games.html#tr=soft&lch=L-16&hl=bar:latent` opens the figure and lights the
bar. The elements each page can light are listed by `targets()` in `penumbra/site/tools.py` and carry
`data-target` in the page.

```
# 1. the model, in llama-server (--jinja: tool calls); about 5.6 GB of VRAM
D:\llm\llama.cpp\bin\llama-server.exe -m D:\llm\models\Qwen3-8B-Q4_K_M.gguf -c 8192 -np 1 -fa on --jinja --host 127.0.0.1 --port 8080
# 1b. the embedding model that reads what a request means (penumbra/site/meaning.py), on the CPU
D:\llm\llama.cpp\bin\llama-server.exe -m D:\llm\models\Qwen3-Embedding-0.6B-Q8_0.gguf --embeddings --pooling last -ngl 0 --port 8081
# 2. the guide, between the pages and the models (without 1b, requests are read by keywords)
python -m penumbra.site.chat --server http://127.0.0.1:8080          # http://127.0.0.1:5056; --embed http://127.0.0.1:8081 by default
python -m penumbra.site.meaning --eval                               # meaning vs keywords on held-out phrasings
python -m penumbra.site.chat --mock                                  # no model: a scripted guide, to try the drawer
python -m penumbra.site.chat --ask "How often did the villager find the mafioso on L-16 soft?"   # one question, no browser
# 3. the pages (npm run dev or npm run preview); the drawer finds the guide at http://127.0.0.1:5056
```

For a guide at another address, build the pages with `VITE_CHAT_URL=https://.../` and start the guide with
`--origin https://<the site's origin>`. Browsers may call it only from localhost and those origins.

The same tools, without the guide, for any MCP client:

```
claude mcp add penumbra-site -- python -m penumbra.site.mcp_server            # Claude Code
python -m penumbra.site.mcp_server --base https://example.org/penumbra/       # links become whole URLs
```

## Rebuild the data

Every number on the site comes from `public/data/*.json`. These files are tracked, and they are built from the
tracked event logs:

```
python penumbra/analysis/site_data.py                     # all files, about 40 s
python penumbra/analysis/site_data.py --only channels     # some of them
python -m pytest tests/test_site_data.py                  # the numbers against the reports; the tracked copies are current
```

Run it after a log, a label file or `readings.json` changes, and commit the JSON with that change. The script
reads no tensors and writes the same bytes on every run.

- `readings.json`: counts that the reports give from reading games by hand, because those games have no label
  files. The site marks them "read by hand". The script fails if their Mafia wins differ from the log.
- The showcase games are picked by hand: `SHOWCASE` in `site_data.py` names each game and says why.

## Where things are

| Path | What |
|---|---|
| `src/scenes.ts` | the nine scenes: id, order, light or dark |
| `src/content/en.json` | every word of the site (a translation is one more file with the same keys) |
| `src/theme/tokens.css` | colours of the light and the dark half, the paper-to-ink mix, fonts |
| `src/hooks/` | `useDrag` (the one drag), `useDusk` (the background), `useHashState` (figure state in the URL), `useData` |
| `src/components/` | `Puppet` (the cut-outs), `Thumbs` (the pictures on the main page), `Charts` (meters, the lens strip), `Ask` (the guide's drawer) |
| `penumbra/site/` | `tools.py` (the read-only tools), `routes.py` (plain requests, no model), `guard.py` (the guardrails), `chat.py` (the guide's server), `mcp_server.py` |
| `src/components/Spotlight.tsx`, `Tour.tsx`, `Navbar.tsx` | the pointer, the tours, the bar on top of every page |
| `src/pages/` | `Intro`, `Home` (Penumbra), `Umbra`, `ScenePage` |
| `src/blocks/` | one file per scene |

## Not done

- A deploy workflow. The guide needs a machine with the model wherever the site is published.
- Checked only in Chrome (desktop and a 390 px phone viewport: mouse, touch, keyboard, reduced motion). No Firefox
  or Safari.
