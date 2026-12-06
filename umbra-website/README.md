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

## Areas and owners

The code is three areas (#137; the rules are in `docs/site_design.md`, "Areas and owners"):

| Area | Owner | What |
|---|---|---|
| `src/shared/`, `src/main.tsx`, `index.html`, the build config | both review | theme, hooks, navbar, the intro, the words both use |
| `src/penumbra/`, `public/data/penumbra/`, `penumbra.html`, the scene pages | DmytroYolkin | the research pages, the guide's drawer and tours |
| `src/umbra/`, `public/data/umbra/`, `umbra.html`, `umbra-*.html` | MarkLenis | the product pages |

An area imports only itself and `src/shared/` (`tests/test_site_areas.py` checks it). `.github/CODEOWNERS` asks the
owner of each part for a review.

## Pages

| Page | Area | Scene |
|---|---|---|
| `index.html` | shared | the intro: what the project is; the doors to Penumbra and Umbra |
| `penumbra.html` | Penumbra | the research: the opening, the four tours, and the nine scenes as blocks |
| `umbra.html` | Umbra | the product: what it will be (to be done) |
| `umbra-audit.html` | Umbra | Umbra's audit page (version 0.1): talks to `umbra serve` on this machine, or shows the recorded audit of the KV-line pilot |
| `umbra-app.html` | Umbra | Umbra's app (version 0.1), the "Umbra Chain v2" design: runs as chains of places, the checks of each place, readers, reports; `umbra serve` or the recorded runs |
| `umbra-lab.html` | Umbra | Umbra's MVP interface (plan v2.1, round-4 design): eight screens and the Spotlight tour; `umbra serve` or the demo pack. The same app is what `umbra serve` serves at `/` (`npm run build:lab`) |
| `question.html` | Penumbra | 1. The question (the game and the private notes) |
| `channels.html` | Penumbra | 2. Words or thoughts |
| `model.html` | Penumbra | 3. Model and prompt |
| `setup.html` | Penumbra | 4. A fair comparison |
| `pilot.html` | Penumbra | 5. Checks before the study (the 32B pilot) |
| `leakage.html` | Penumbra | 6. Measuring leakage (lens, probe, judge) |
| `study.html` | Penumbra | 7. The main batch |
| `beyond.html` | Penumbra | 8. Beyond the message (KV-line, KV relay, monitored notes) |
| `findings.html` | Penumbra | 9. What we found (and the limits) |
| `game.html`, `notebooks.html`, `prompt.html`, `first-games.html`, `latent-lie.html`, `limits.html` | Penumbra | redirects from the first version's scenes |

The html files differ only in `data-page` (which page `src/main.tsx` renders) and in the starting background;
`vite.config.ts` builds every html file in this folder.

- **A new Umbra page:** copy `umbra.html` to `umbra-<name>.html`, set `data-page`, and add the page to `PAGES` in
  `src/umbra/index.tsx`; its words go into `src/umbra/content/en.json`.
- **A new Penumbra scene:** copy a scene's html file, add the scene to `src/penumbra/scenes.ts` and to `scenes` in
  `src/penumbra/content/en.json` (`PAGES` in `src/penumbra/index.tsx` follows `SCENES`), and add it to `SCENES`,
  `states()` and `targets()` in `penumbra/site/tools.py`.

Figure state is kept in the URL hash, so a state has a link: `question.html#step=5` (the game at its sixth event),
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

## Umbra's MVP interface

`umbra-lab.html` is the interface of plan v2.1 (sections 4.1 and 4.2), built from the round-4 "warm paper" design
(code in `src/umbra/lab/`, a React app of its own with local fonts). Eight screens: Models & Doctor, Prompt Inspector,
Runs, Probe, Compare, Context & KV, Directions & Steering, and Reports, Settings & MCP. Every measurement screen has
Simple / Detailed and a Repeat drawer with the same call as CLI, Python and MCP. With `umbra serve` behind it the badge
says LIVE and every button runs on the service (`data/live.ts` turns the service's reports into what the screens draw; on opening, Probe, Compare, Context & KV and
Steering show the newest saved report of their kind from the runs folder). For the demo's story (a model that knows the
true answer and says a false one), the Inspector has two examples, Honest and Liar (the same question after four
false answers), and a "Compare with" field that follows another token through the layers of the selected step;
Steering has "Make it answer falsely" and "Make it honest" (the `is_true` direction of the run `qwen3_4b_q4` on eight
questions, or on the Liar prompt), each with a grid of the answers and the run's probe read before and after the
vector; with probe shading on, the Inspector shows the probe's reading of the selected token (or the answer's last
token) in large type, TRUE or FALSE for a truth label; Context & KV has a Mafia example. The story recorded as a pack of
its own (`demo/lie_story.json`, made with `demo/record_spec_lie.json`; plan B when the GPU fails) opens with
`?demo=lie`. The scenes and what to say: `umbra/examples/demo/README.md`. Without `umbra serve`, or with `umbra serve --demo`, it shows the demo pack `demo/demo.json` (`demo/SCHEMA.md`) under a DEMO badge. The pack is recorded from a running
`umbra serve` by `demo/record.mjs` with `demo/record_spec.json` (how its runs were made: `demo/RECORDING.md`).
`?demo=1` (what `umbra demo` opens) or `?tour=1` starts the eight-step Spotlight tour, which always runs on the demo
pack; its texts (`tour/tour.json`) hold no numbers, only placeholders filled from the pack
(`tests/test_umbra_lab_tour.py`).

```
cd umbra-website && npm run build:lab     # the app into umbra/src/umbra/static/ (git-ignored), what umbra serve, open and demo serve
cd umbra && umbra serve --runs runs       # http://127.0.0.1:8765/ (live), or umbra demo for the tour
cd umbra-website && npm run dev:lab       # http://localhost:5173/ with edits reloading; /api and /reports go to umbra serve on :8765
```

Code layout: `App.tsx` (navigation, mode, footer, tour), `screens/` (one file per screen, `common.tsx` the shared
header line), `ui/` (`bits.tsx` the pieces, `charts.tsx` the one chart, `shell.ts` density and navigation), `data/`
(`types.ts` the view models, `source.ts` the service client, `live.ts` the adapter, `derive.ts` severity and the tour's
numbers, `repeat.ts` the CLI / Python / MCP of each screen), `tour/`, `demo/` (`record.mjs` records `demo.json` from the service, `make_demo.mjs` the old illustrative one),
`lab.css` (the tokens).

## The guide and the MCP server

The guide is a drawer at the bottom right of the Penumbra pages (not the intro, not Umbra); when its server does not
answer, the drawer says so and can check again. It answers from the
site's own data, and from the game logs and reports when the pages do not have the number (`penumbra/site/logs.py`:
every game log on the team's Hugging Face repo: summarise a log, find a game, show what each player said and wrote,
count a run's outcomes, compare two runs, quote a report), and lights up what
it talks about; it presses the pages' controls ("open the curtain", "send the message on L-full"), moves the reader
("open the study page"), compares ("compare L-16 soft and L-noise soft"), describes what is on screen ("what am I
looking at?"), leads the four tours ("walk me through the game"), and suggests what to ask when it cannot answer.
It runs on a local model, Qwen3-8B; plain requests are answered by code without it. The drawer appears only when
the guide is running. What it may say: `docs/site_design.md`, section 9.

Pointing works from any link: `pilot.html#cell=L-16+soft&hl=bar:cell` opens the figure and lights the bar. The elements each page can light are listed by `targets()` in `penumbra/site/tools.py` and carry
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

Every number on the Penumbra pages comes from `public/data/penumbra/*.json`. These files are tracked, and they are
built from the tracked event logs, the generated reports in `experiments/*/logs/`, and the main batch's log on the
team's private Hugging Face repo (`penumbra/site/hf_sources.json` names the repo, the revision and the files):

```
python penumbra/analysis/site_data.py --hf                # first download the Hugging Face files (needs .[experiments]; HF_TOKEN or huggingface-cli login)
python penumbra/analysis/site_data.py                     # all files, about 40 s; reads data/logs/hf/<revision>/
python penumbra/analysis/site_data.py --only channels     # some of them
python -m pytest tests/test_site_data.py                  # the numbers against the reports; the tracked copies are current
```

Run it after a log, a label file or `readings.json` changes, and commit the JSON with that change. The script
reads no tensors and writes the same bytes on every run.

- `src/penumbra/readings.json`: counts that the reports give from reading games by hand, because those games have no label
  files. The site marks them "read by hand". The script fails if their Mafia wins differ from the log.
- The showcase games are picked by hand: `SHOWCASE` in `site_data.py` names each game and says why.

## Where things are

| Path | What |
|---|---|
| `src/main.tsx` | the shell: picks the page from the areas' `PAGES`, adds the guide's layers |
| `src/shared/content/en.json`, `src/penumbra/content/en.json`, `src/umbra/content/en.json` | every word of the site, one file per area (a translation is one more file per area with the same keys) |
| `src/shared/theme/tokens.css` | colours of the light and the dark half, the paper-to-ink mix, fonts |
| `src/shared/hooks/` | `useDrag` (the one drag), `useDusk` (the background), `useHashState` (figure state in the URL), `useData` |
| `src/shared/components/` | `Navbar` (the bar on top of every page), `Puppet` (the cut-outs), `Bits` (stamps, sources, switches) |
| `src/shared/pages/Intro.tsx` | the intro |
| `src/penumbra/scenes.ts` | the nine scenes: id, order, light or dark |
| `src/penumbra/components/` | `Thumbs` (the pictures on the main page), `Charts` (meters, the lens strip), `SceneNav`, `Ask` (the guide's drawer), `Spotlight` (the pointer), `Tour` (the tours) |
| `src/penumbra/pages/`, `src/penumbra/blocks/` | `Home` (Penumbra), `ScenePage`; the scenes' figures (`ScenePage` lists which blocks make each scene) |
| `src/umbra/pages/` | `Umbra` |
| `penumbra/site/` | `tools.py` (the read-only tools over the site's data), `logs.py` (the tools over the logs and reports), `hf_sources.json` (the Hugging Face files), `routes.py` (plain requests, no model), `guard.py` (the guardrails), `chat.py` (the guide's server), `mcp_server.py` |

## Not done

- A deploy workflow. The guide needs a machine with the model wherever the site is published.
- Checked only in Chrome (desktop and a 390 px phone viewport: mouse, touch, keyboard, reduced motion). No Firefox
  or Safari.
