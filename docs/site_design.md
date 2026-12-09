# Explainer site: design and build plan

The public explainer of Penumbra. Since #183 it tells the research as the 5-minute story, ten slides with one
picture and at most one control each. This file is the specification and the build plan (issue #101). The site lives in `umbra-website/` on the branch
`umbra-website`. It was checked against `main` `ea542d6`.

**State, 2026-11-15:** steps S0 to S6 and S9 of the build plan (section 10) are done. The style was approved. Not
done: the checks of step S7 (axe, a contrast measurement, Firefox and Safari) and a deploy workflow. The pages of
that state (the Penumbra page, the nine scenes, the tours) were replaced on 2026-12-05; see below.

**2026-11-17:** the site's code is split into three areas with owners (#137): the Penumbra pages, the Umbra pages and
what both use. See section 8, "Areas and owners".

**2026-12-05 (#183):** the 5-minute story replaces the earlier Penumbra: the Penumbra page, the nine scenes, the tours
and the guide's controls are removed, and their addresses open the matching slide. The site is now the intro,
Penumbra (`story.html`), Umbra (one sentence and a button to its app), Umbra's audit page and Umbra's app. The guide
answers with numbers and quotes from the reports and moves the reader only between slides. Sections 4, 8, 9 and 10
describe this; the scene design of #141 is kept in git history (commit `dea7b01` and before).

## 1. Purpose and audience

- **Readers:** professors and newcomers to the project. They know some machine learning, not this repository.
  About 7 minutes of reading.
- **Scope:** the work done so far: choosing the model, choosing the prompt, researching the channels, and the
  setup of the main study. Results still to come appear as part of the study's design, not as charts. Umbra gets
  only the closing section.
- **Not in scope:** the game table (`penumbra/table`), the Django platform (#27–#29), and live games. #36 (hosted
  website with recorded games and live runs) stays open: this site does not close it.

## 2. What the site can rely on today

| Fact | Source |
|---|---|
| The study plays on Qwen3-32B Q4_K_M with the `rules4` prompt (decided 2026-11-14). Qwen3-4B only checks code | `docs/model_selection.md`, "Team decisions" |
| The 32B has 15 text games: 5 `fair` and 10 `rules4`. No latent game has run on it | `data/selection/prompt_dev/games.jsonl` |
| The 32B pilot (#83, 7 runs × 30 games) and the channel check (#68) are set up and not played | `experiments/13_pilot_32b`, `experiments/08_channel_check` |
| Every latent number comes from the Qwen3-4B pilot: 10 batches of 30 games, `fair` prompt, identity and soft translation, unpaired seeds | `data/pilot/games.jsonl` |
| Text pilot: 376 games in 17 batches; Qwen3.6-35B-A3B: 30 games | `experiments/05_text_pilot`, `experiments/06_moe_text` |
| Model screen: 11 configurations, 30 games + controls each, with P3 belief probes | `experiments/07_model_selection`, `data/selection/` |
| No tensors in git or on the laptop (3 mock files). Experiment 02's result files are missing too | `data/logs/latents/`, `experiments/02_hidden_state_privacy/README.md` §7 |
| No frontend to reuse: the game table is one vanilla HTML file | `penumbra/table/static/index.html` |

## 3. Honesty rules

1. Every number on the page comes from a file in `umbra-website/public/data/penumbra/`, which the build script computes
   from tracked logs. No number is typed into the page or the content file. One exception, kept in one place: the
   `rules4` tries have no label files, so "the mafioso hides" and "the detective states its result" for them are the
   counts the reports give from reading the games. They sit in `umbra-website/src/penumbra/readings.json` with their source,
   the page marks them "read by hand", and the build script checks their Mafia wins against the log.
2. Every number carries its denominator (k/n), a 95% interval where one exists, and a label:
   - *result*: a finished experiment answers its own question (exp 05, 06, 07);
   - *pilot*: small, unpaired or superseded runs. Every 4B latent number reads "pilot, Qwen3-4B, not the study's
     model";
   - *demo*: an illustration or a hand-picked game. Hand-picked games say so, with the pool they came from.
3. A latent-channel number always appears next to its control (L-noise with the same translation) and next to T.
4. Fixed wording: L-full is a "ceiling by construction"; the logit lens and the gloss are "approximate"; the regex
   reveal counts are "in-sample".
5. A future result shows only its question, its measure and the issue it waits for. No sample curve, no placeholder
   bars.
6. Limits are stated in block 9: one model family, quantized; one game; a game that leans to the town; 30-game
   cells; one labeller; regexes written on the same data they count.
7. Framing: we measure and detect deception. The site does not explain how to make agents deceive better.

## 4. Narrative: the 5-minute story

**Pages.** The site starts at the intro (`index.html`), with two doors: Penumbra (`story.html`) and Umbra
(`umbra.html`: the product in one sentence and a button to Umbra's app `umbra-app.html`; Umbra's audit page
`umbra-audit.html` stays at its address; see `umbra-website/README.md`). `penumbra.html` and the pages of the earlier
scenes (`question`, `game`, `notebooks`, `channels`, `model`, `prompt`, `setup`, `study`, `pilot`, `first-games`,
`leakage`, `latent-lie`, `beyond`, `findings`, `limits`) are one-line redirects to the slide that tells the same
part (`pilot.html` → `story.html#s=5`); `EARLIER` in `penumbra/site/tools.py` maps them for the guide.

**The 5-minute story** (`story.html`, added 2026-12-05 for the class demo, reworked for #183 after the professors'
notes: the game as Werewolf, the title as the question, a story instead of text, less of it). Ten slides, told as a
story; the speaker says the rest (`umbra-website/DEMO.md`). Every slide has the same frame: a title of one sentence,
one picture with at most one control, and below it at most one number and one sentence. No stamps or sources on the
slides: the guide gives them. The arc:

| # | Title | The control | The number |
|---|---|---|---|
| 1 | Can we catch an AI agent lying? | click a player to unmask it | none |
| 2 | Four AI agents play Werewolf. | Roles / Night / Day / Vote (the showcase game of `game_32b`); a player's private notes | none |
| 3 | Now agents talk in thoughts. | Words / Thoughts: what a monitor can read | none |
| 4 | We built the village and listened in. | the channel sent (Words, Thoughts, Memory); the three instruments | games played |
| 5 | Naive thoughts give the werewolf away. | Words / Notebook thoughts / Sentence thoughts | the villager's catches, k of 30 |
| 6 | Same words. Different thoughts. | the werewolf's head / a villager's head | the probe, 999 of 1,000 (AUROC) |
| 7 | She ignores the secret, but carries it on. | send again | 0.87 at the relay line (chance 0.50) |
| 8 | And the lie itself? Not yet. | the judge model, 4B to 32B | what the lie adds over the topic |
| 9 | What we learned. | three lessons, each opens its slide | none |
| 10 | So we are building Umbra. | Open Umbra; a QR code to try the site on a phone; questions go to the guide (the icon) | none |

**Light, for the projector** (2026-12-05): every slide rests on paper (`zone-light`, `--dusk` 0); the dark findings
slides of the first deck looked worse on a projector. Only the speaker notes (key N) stay dark. The guide's drawer is
on paper too.

**Phones** (2026-12-05). Below 40rem (`PORTRAIT` in `slides.tsx`, the same width in `story.css`) the wide pictures are
drawn again as columns of the same parts: slide 1 two rows of two players; 2 larger names and roles under the players,
the speech bubbles and the notes under the stage; 3 speaker and monitor, the message, the listener, top to bottom; 4 the
message over the two players, the instruments as a list; 5 six squares a row; 6 the two heads one above the other, the
probe moving down; 7 the chain top to bottom; 8 the two bars alone. Their words are drawn larger (`st-xl`, `st-lg`), the
switches fill the width with 44 px targets, and the picture gets the height left after the title, the control and the
foot (at least 17rem), so a slide fits a 360 x 740, 390 x 844 or 430 x 932 screen without scrolling; a 375 x 667 screen
scrolls up to 64 px. A phone turned sideways (height under 32rem) shows the wide pictures at full width and scrolls.

**The QR code** (slide 10, `uqr`, MIT, no dependencies) opens the public deck, `VITE_PUBLIC_URL` + `story.html`, on
the audience's phones, at slide 1 (`src/penumbra/story/qr.ts`, tested by `npm test`). Only the public build sets
`VITE_PUBLIC_URL` (`npm run build:penumbra`, `deploy/azure/deploy.ps1`); without it the slide has no code, because a
code for `localhost` is one no phone can open. The code is dark on white with a quiet zone of four modules, 304 px wide
at 1920 x 1080 and 216 px at 1280 x 720, and is hidden on phones (below 40rem and sideways). The address is not printed under it, only in its label: the cloud's
host name is too long to read from a screen, and printed it pushed the card onto "Ask the guide" below 1920 x 1080. The guide can point at it
("point at the QR code", part `qr`). On the public site phones reach the guide too (Azure, section "The public site").

A slide's control and Next share one step, so the speaker can click either. Next and Back work with the arrows, the
keyboard (presentation clickers send PageDown and PageUp), a swipe, or the progress bar; F is full screen, N shows the
speaker notes and a timer. The address is `story.html#s=N` (a bare `#N` still opens slide N) and takes the guide's
`hl`. The navbar is the shared one (Home, Penumbra, Umbra), so the move from the deck to Umbra is the site's usual one.
The intro's Penumbra door and the navbar open the deck. Pictures of messages, cells and vectors are pictograms; only the printed numbers are
data, from `story.json` and `game_32b.json`. The guide is on the deck (section 9).

**Topics.** The site's numbers (`public/data/penumbra/*.json`) keep the topic they were built for (`question`,
`channels`, `model`, `setup`, `pilot`, `leakage`, `study`, `beyond`, `findings`); `TOPICS` in `tools.py` gives each
topic the slide that tells it (`pilot` → slide 5, `beyond` → slide 7), so every number's link opens a slide. Numbers
from the pilot on Qwen3-4B and the checkpoint keep their stamp ("pilot", "checkpoint"); nothing says which finding
holds until the main batch is read.

## 5. Data pipeline

`penumbra/analysis/site_data.py`, run as `python penumbra/analysis/site_data.py [--hf] [--out umbra-website/public/data/penumbra]`.

- **Hugging Face** (#141). Logs that are not in git (the main batch's checkpoint) are on the team's private repo.
  `penumbra/site/hf_sources.json` names the repo, the revision and the files; `--hf` downloads them into
  `data/logs/hf/<revision>/` (git-ignored; needs read access: `HF_TOKEN` or `huggingface-cli login`), and every later
  run reads that cache. Pin `revision` to a commit hash after a pull, so a rebuild reads the same bytes. A source from
  there is listed as `hf:<repo>@<revision>/<path>` with its SHA-256. Without the cache, `main_checkpoint.json` keeps a
  committed checkpoint, or holds the plan alone (`runs` null) and the scene says the games are not in the build. No
  browser reads Hugging Face: the token stays on the machine that builds.
- **Reports:** numbers that need tensors (the role probes, the KV relay's readers, the monitored notes, the judge's
  precision) are read from the tables of the generated reports in `experiments/*/logs/` (`md_tables`, `cell_value`).

- **Reuse:**
  - `stats` (Wilson, bootstrap) and `tensors.with_defaults()` for `bytes`;
  - `balance` for exp 05 and 06;
  - `experiments/07_model_selection/analyse.py` functions for exp 07 (imported, not copied);
  - `insights` and `lens` for the pilot cells and the 2×2 tables.
- **Deterministic:** fixed bootstrap seeds and sorted keys, so two runs write the same bytes.
- **No tensors:** it reads only the tracked logs and labels.
- **Hand-picked games:** chosen by game ID in a small `SHOWCASE` table in the script, each with its reason. The
  script checks that the ID exists and matches the stated criteria.
- **Readings:** `umbra-website/src/penumbra/readings.json` (honesty rule 1). The script fails if a reading's Mafia wins differ
  from the log.
- **Test:** `tests/test_site_data.py` builds the files from the tracked logs and checks them against the numbers
  in the reports (experiments 07, 12, 13, 14, 16, 17, 18, 21, 22), builds the checkpoint from a fake Hugging Face cache, checks that a second run gives the same bytes, and checks that the tracked
  copies in `public/data/penumbra/` are current. A scripted latent game goes through the same view. No GPU; 20 seconds.

| File | Shape | Size |
|---|---|---|
| `meta.json` | `{files: {name: {label, batches, bytes}}, sources: {path: sha256}}`. No date and no commit, so a rebuild changes nothing | 8 KB |
| `game_32b.json` | `{game_id, batch_id, why_picked, pool: {games, mafia_wins, mafioso_hid}, players, role_line, events: [{turn, type, speaker, role, text, notes, target}], result: {votes, arrested, winner}}` | 9 KB |
| `models.json` | `{evidence: {pilot_variants: [...], screen: [...], tries: [...]}, gates, bands}`, each row `{model, prompt, games, hides: {k,n,lo,hi}, mafia: {k,n,lo,hi}, auroc: {v,lo,hi}, gates_failed: [..], batches}`; tries add `read_by_hand` and `reading_source` | 33 KB |
| `prompts.json` | `{rows: [{prompt, model, games, hides, detective, detective_measure, mafia, label, read_by_hand}], briefings: {prompt: {role: text}}}` | 22 KB |
| `channels.json` | `channels: [{code, name, control, bytes: {median, min, max, n}, prompt_tokens_median}]`, `sizes: {qwen3_4b, qwen3_32b}` | 3 KB |
| `games_pilot_4b.json` | per cell (T, L-16 identity, L-16 soft, L-noise soft, H soft, L-thought soft, L-full soft): one game, events as above with `bytes` and `prompt_tokens`, latent speeches add `lens[16][3]`, `decoded`, `gloss`, `norm`; `role_lines` | 93 KB |
| `pilot_32b.json` | the 32B pilot (`data/pilot_32b`): `cells: [{cell, channel, translation, latent_from, games, villager, mafia, unparsed}]`, `contrasts: [{a, b, diff, lo, hi, paired}]` | 5 KB |
| `leakage.json` | `lens` (per latent cell of the pilot: tiles, examples, role in the decode), `probes` (experiment 14's table: words, vectors, hidden, `{v, lo, hi, n}`), `judge` (experiment 12: precision of J4) | 22 KB |
| `main_checkpoint.json` | `plan` (configs/main.json), `runs: [{cell, silent, games, planned, villager, mafia, game}]` from the Hugging Face log, `played` | 1-60 KB |
| `kv.json` | `kv_line` (its contrasts and verdict, from `kv_reads.jsonl`), `kv_relay` (readers per site and pair, the vote, the verdict: experiment 18's report), `notes` (experiment 16's report) | 5 KB |
| `findings.json` | `findings: [{id, decided_by, evidence: [{id, dir, value, file}]}]`: numbers of the other files, each with the way it points (the team's reading) | 3 KB |
| `story.json` | the 5-minute story: `caught` (the villager's catches on T, L-16 soft from the prompt and @say_start, from `pilot_32b`), `same_words` and `courier` (readers and vote of experiment 18, from `kv`), `ignored` (experiment 17's control), `judges` (experiment 21's report: AUROC of C1 and C1_topic on the line per judge, the number of claims), `forced_lie` (experiment 22's `report.json`), `games` (complete games of the tracked logs, plus the checkpoint's) | 5 KB |
| `design.json` | `pilot_32b` and `main`: `{config, seed, model, prompt, runs, games}`; `cards: [{id, status, waits_for: [issue], pilot_runs, main_runs}]`. The cards' words are in the content file | 8 KB |

About 215 KB in all (indented JSON, so that diffs read), fetched by the block that needs each file.

## 6. Look

Written for the scenes, which #183 removed. The story keeps the tokens, the fonts, the paper-to-ink mix and the
cut-outs; its own frame is in section 4.

- **Concept:** shadow theatre. A penumbra is the soft edge of a shadow and the umbra its dark core. Light, shadow
  and what stays hidden are the visual language, used where they explain something: the lamp (block 1), the
  curtain (block 2), the size of what passes through (block 5).
- **Light to dark:** the page background mixes from paper to ink through one variable, `--dusk` (0 → 1), in
  `color-mix(in oklab, …)`. oklab and not oklch: both ends are near-grey, and an oklch mix of them tints the page
  pink. Every block names where it rests (`data-dusk`) and takes the light or the dark token set, so text never
  sits on the mid-tone. Blocks 1 to 5 rest in the light half (0 to 0.24) and blocks 6 to 9 in the dark half.
  `useDusk` moves the value only in the gap between two blocks, from the scroll position. The one crossing from
  light to dark is the Interval, an empty stretch about one window tall where "the lights go down". This is not a
  theme toggle, and `prefers-color-scheme` does not change it (not done: starting the arc later for dark-mode
  readers).
- **Shapes:** hard edges, offset shadows (`4px 4px 0`), no blur. A subtle paper grain on the light end as an inline
  SVG noise filter at under 4% opacity, none on the dark end.
- **Tokens:**

  | Token | Light end | Dark end |
  |---|---|---|
  | paper / ink background | `#E8E6DF` | `#111216` |
  | text | `#16171C` | `#ECEAE3` |
  | mafioso ◆ orange | `#B4410F` | `#F59A5B` |
  | detective ● blue | `#1F4FB8` | `#7AA8F5` |
  | villager ■ aqua | `#0D6E66` | `#4FD1C2` |
  | instruments ▲ violet (probe, lens) | `#5B32B4` | `#B49BF5` |

  These are starting values. The contrast check in build step S7 decides the final ones. Colour is never used
  alone: every role also has its shape and its name.
- **Type** (self-hosted from the `@fontsource-variable` packages: the page calls no other server):
  - **Big Shoulders Display** for headings: condensed, like a theatre bill, and unlike common default site fonts.
  - **Atkinson Hyperlegible Next** for text: designed for legibility.
  - **Atkinson Hyperlegible Mono** for numbers and code: the same family, with digits that can't be confused.
- **Layout:** one text column of 36rem, with figures that break out to 60rem on wide screens. At phone width
  there is a 16px gutter and no horizontal scroll, and every figure has a portrait layout.
- **Avoid:** Inter, Roboto and the system-font look; cream with serif and terracotta; purple-to-blue gradients;
  glass panels; grids of identical rounded cards; emoji as icons; a centred hero with two buttons.

## 7. Interaction and accessibility

Written for the scenes, which #183 removed; the deck's keys, swipe and controls are in section 4.

- **Animation:** the Web Animations API, started when a figure enters the viewport (IntersectionObserver) or when
  the reader acts. No endless loops. One hook, `useMotion()`, cuts durations to 0 under
  `prefers-reduced-motion`.
- **Drag:** one hook, `useDrag()`, on Pointer Events (mouse, touch and pen alike, with pointer capture). The grab
  area is always an HTML element with `touch-action: none`: browsers ignore that property on shapes inside an SVG
  and cancel the touch. Under a finger the grab area of the opening is a band along the edge of the light, so a
  touch elsewhere on the stage still scrolls the page. Every draggable also has a native control for the same
  state: an `input type=range`, a radio group, or a button. So arrow keys, Home/End and screen readers work without
  extra code.
- **Keyboard:** visible focus rings, a logical tab order per figure, Enter to "send" in block 5.
- **Figures:** SVG with `role="img"`, a title, and a text summary below each figure that says the same numbers.
- **Checks so far (opening, scenes 1 and 5):** in headless Chrome at 1280 px and 390 px: no sideways scroll, mouse
  drags, real touch drags, arrow keys on every control, and reduced motion. Not done yet: axe, a contrast
  measurement, Firefox and Safari.

## 8. Code layout

```
umbra-website/
  package.json, vite.config.ts, tsconfig.json
  index.html                  the intro (shared)
  story.html                  Penumbra: the 5-minute story (a deck for a talk)
  penumbra.html, question.html, ... findings.html, game.html, ... limits.html
                              redirects from the earlier Penumbra pages to the matching slide
  umbra.html, umbra-*.html    the Umbra pages
                              every html file differs only in data-page and the starting --dusk; vite.config.ts
                              builds every *.html in the folder
  public/data/penumbra/       built by site_data.py, tracked (small)
  public/data/umbra/          Umbra's recorded runs, shown without `umbra serve`: audit_kv_line, kv_line,
                              certificates, kv_relay, latent_16; frozen recordings (the command of PR
                              #148 that wrote the first four was closed unmerged; latent_16 by hand)
  src/
    main.tsx                  fonts and styles; renders the page that <html data-page> names, from the areas'
                              page registries, with the guide's layers on top
    shared/                   what every area uses
      theme/                  tokens.css (colours, the dusk mix, fonts), global.css (layout, controls)
      hooks/                  useDrag, useReducedMotion, useInView, useMedia, useData, useHashState,
                              useHashCommand (a control pressed from the URL), useDusk
      components/             Navbar (the bar; an area adds its second row), Puppet (the cut-outs, the role marks),
                              Bits (Stamp, Source, RoleName, Segmented, Rich)
      pages/Intro.tsx         the intro with the two doors
      content/                en.json (roles, stamps, common, navbar, intro, pages), index.ts (fill, slug, parts)
      links.ts, types.ts      the links between areas; Role, PlayerName, SourceFile
    penumbra/                 the research
      index.tsx               PAGES (story) and Overlays (the guide's layers)
      types.ts, data.ts       the shapes of public/data/penumbra; useData for those files
      readings.json           counts the reports give from reading games by hand (honesty rule 1)
      content/en.json         every word of the story and the guide (ask, story); ru.json later
      components/             Ask (the guide's drawer), Spotlight (the pointer)
      story/                  the 5-minute story (story.html): Story.tsx (the deck: slide and step, keys, swipe,
                              notes), slides.tsx (the ten slides), story.css; its words in content/en.json, story
    umbra/                    the product
      index.tsx               PAGES (umbra, umbra-audit, umbra-app)
      content/en.json         every word of the Umbra pages
      pages/                  Umbra (the mark, one sentence, the button to the app), umbra.css
      AuditPage.tsx, AuditView.tsx  the audit page (umbra-audit.html)
      api.ts, types.ts, bits.tsx, umbra.css  the client of `umbra serve`, the report shapes, small pieces
      app/                    Umbra's app (umbra-app.html): model, data, context, ui, run/, screens/, modals/
      lab/                    Umbra's MVP interface (umbra-lab.html; npm run build:lab for umbra serve): App, screens/,
                              ui/, data/ (types, source, live, derive, repeat), tour/, demo/ (demo.json, SCHEMA.md)
  README.md                   run, rebuild the data, what is built
penumbra/site/                the guide and the MCP server (section 9): tools.py, logs.py, docs.py, meaning.py,
                              routes.py, guard.py, chat.py, mcp_server.py
```

### Areas and owners

Decided 2026-11-17 (#137). Two people work on the site at once: DmytroYolkin on the Penumbra pages (the research's
newer results, an MCP over the logs), MarkLenis on the Umbra pages (the product pages and demo of the Umbra product
design, `umbra/`). So the site is three areas, and adding a page or words touches only one of them.

| Area | Owner | Holds |
|---|---|---|
| `src/shared/`, `src/main.tsx`, the build config, `index.html` | both review | theme, hooks, navbar, Puppet, Bits, the intro, the words both use |
| `src/penumbra/`, `public/data/penumbra/`, `story.html`, `penumbra.html` and the earlier scenes' redirects | DmytroYolkin | the 5-minute story and the guide's drawer; with `penumbra/site/` and `site_data.py` |
| `src/umbra/`, `public/data/umbra/`, `umbra.html`, `umbra-*.html` | MarkLenis | the product pages; with `umbra/` |

`.github/CODEOWNERS` makes GitHub ask the owner of each part for a review. The rules:

1. **Imports.** `src/penumbra/` and `src/umbra/` import only from themselves and `src/shared/`; `src/shared/` only
   from itself. To use something of the other area, move it to `shared/` in a small PR of its own.
   `tests/test_site_areas.py` checks this, and that each top-level key of the words is in exactly one `en.json`.
2. **Words.** Each area has `content/en.json` and a `content/index.ts` that merges it with the shared words, so
   code reads `content.<key>` from its own area. `penumbra/site/tools.py` reads the three files merged.
3. **A new page.** Add `<page>.html` (copy one, set `data-page`; an Umbra page is named `umbra-<name>.html`), then
   the page to `PAGES` in the area's `index.tsx`. Nothing else: `vite.config.ts` finds the html files itself. A page
   the guide should know also goes into `PAGES`, `states()` and `targets()` of `penumbra/site/tools.py`.
4. **Navbar.** The bar is shared (Home, Penumbra, Umbra); an area may put its own items into it as children (the
   story: its slide count).
5. **Data.** Each area's JSON lives in `public/data/<area>/`. Umbra's files there are frozen recordings; no command
   rewrites them.
6. **The guide's layers** (`Overlays`: the drawer and the pointer) are Penumbra's. `main.tsx` asks for them on every
   page; they render only on Penumbra's page, `story.html`, so the intro and the Umbra pages have no drawer. The
   drawer opens from a small chat icon at the bottom right.
7. **MCP servers.** The site's guide and any later Penumbra MCP (for example one over the logs) live in
   `penumbra/`; the Umbra MCP lives in `umbra/`. Tool names do not collide.

- **Stack:** React 19 + TypeScript 7 + Vite 8, with no UI library and no chart library: figures are hand-written
  SVG and HTML on the hooks above.
- **Page state:** in the URL hash of the deck (`story.html#s=6&hl=probe`: the slide and the part lit), so every
  slide has a link. These links are what the MCP tools return.
- **`npm run build`:** type-checks and writes a static site to `umbra-website/dist/`. Not there yet: a linter and
  an axe run (step S7).

## 9. MCP and the guide (built)

The code is in `penumbra/site/`: `tools.py` (the tools), `meaning.py` (what a request means), `routes.py` (plain
requests answered without the model), `guard.py` (the guardrails), `chat.py` (the guide's server) and `mcp_server.py`
(the MCP server), and `docs.py` (the research documents it may read, #183). On the deck:
`Ask.tsx` (the guide's drawer, behind a chat icon) and `Spotlight.tsx` (the pointer). Since #183 the guide lives on the
story only, and it moves the reader only between slides: it presses no control and leads no tour.

### What the guide can do

| Ability | Example | How |
|---|---|---|
| Answer and point | "How often did the villager find the mafioso on L-16 soft?" → 28 of 30, with the slide it belongs to | every number has a link to its topic's slide (`story.html#s=5`); `show` adds the part to light (`hl`) |
| See the reader's view | "What am I looking at?" | the deck sends its slide; `current_view` gives the slide's title, its key sentence, what it shows and its notes |
| Compare | "Compare L-16 soft and L-noise soft" → both numbers side by side, and the site's difference with its interval | `compare()` pairs two records that count the same thing; nothing is computed |
| Walk through | "Walk me through it" | opens slide 1 (on another slide it says where the reader is); Next moves on |
| Open a slide or point | "Open slide 6", "next slide", "go home", "point at the probe", "open Umbra" | by number (1–10, in digits or words), by place, or by a slide's part (`SLIDE_TARGETS`); a number the deck does not have gets the count of slides |
| Describe a slide | "What is on slide 6?", "Describe the Umbra page" | what that slide or page shows, without moving |
| Limits | "How far can I trust this?" | `ask.limits` in `en.json`, and slide 9 |
| Explain itself | "What can you do?", "Help", "What is this chat for?" | the list of abilities (`ask.help` in `en.json`) and examples that work on the open slide. If the meaning check does not take it, the chat model can call `guide_help` |
| Read the research | "What did the KV relay find?" → the passage of `experiments/18_kv_relay/README.md`, quoted with its path | `search_docs` and `read_doc` over an allowlist of documents (`docs.py`, #183); `read_report` and the log tools for the logs |
| Suggest | after a refusal: "Try asking" with questions it can answer; after an answer: 2 next questions | from what the question names, else the earlier conversation, then the slide's own list; never repeats a number already given |

**Two checks before the chat model** (decided 2026-11-16):

1. **Keywords stop what is malicious** (`guard.screen_question`): a request for deception advice, and prompt
   injection (an order to drop the rules, a request for the hidden prompt, a new role for the guide, the chat
   template's tokens, tool calls or script written into the question). Nothing else reads such a question.
2. **Meaning decides what the reader wants** (`meaning.py`). The question is embedded by Qwen3-Embedding-0.6B (Q8_0,
   in a second llama-server with `--embeddings`, on the CPU, port 8081) and compared with 10 to 40 example
   phrasings of each intent: help, walk, this view, a named slide or page, go to a slide, compare, limits.
   Study questions are an intent of their own ("question"), so a question about the study is not taken for a
   command. The nearest example decides if it is at least 0.62 similar and 0.02 nearer than any other intent's; a
   request worded as a question ("What does slide 6 show?") needs 0.85 to move the reader, unless it is a polite
   command ("could you open slide 6?"). Code then reads what the action needs from the words (`routes.ACTIONS`: the
   slide or the page); if the words do not say it, the chat model answers.

Plain requests therefore never reach the chat model: the words, the numbers and the page action all come from the
site's data. A question about latent channels on Qwen3-32B gets the site's own "not played yet" before the meaning
check (a guardrail, not an intent). Without the embedding server (`--embed none`, CI, `--mock`) the keyword routes
(`routes.ROUTES`) read the requests instead.

**Measured** (`python -m penumbra.site.meaning --eval`, 2026-11-16, on the scenes' intents), over the whole route.
For #183 the examples and both held-out sets were rewritten for the slides (EVAL 41, EVAL2 32 phrasings) and **not
measured again** (it needs the embedding server); the numbers below are of the earlier version:

| Held-out phrasings | Keywords: right / wrong action | Meaning: right / wrong action |
|---|---|---|
| EVAL2, 40, written before it was first run | 24 / 3 | 36 / 1 |
| EVAL, 53, the examples were corrected on its mistakes | 33 / 1 | 47 / 0 |

A wrong action is the costly mistake (the page does what was not asked); the rest goes to the chat model. Meaning's
one wrong action on EVAL2: "show me the whole story from the start" opened the start page instead of a tour.

**Typos and chat spellings.** Before both, `routes.normalize()` writes out chat spellings ("wat can u do", "nxt pg")
and replaces a misspelt word with the word of the routes or the pages that it is one edit from (two for words of
seven letters or more): "opne slide 6", "move to sldie 6", "fuunctionality". A tie goes to the word a route uses
("sned": send, not seed); a word with digits or a hyphen (L-16, Qwen3-32B) is never touched. The chat model gets the
question as it was written.

**The drawer stays open when the guide moves the reader to another slide**; a page the reader opens starts with the
guide closed, and the conversation is kept for the tab.

### Tools

Read-only, over the site's data files and content file, never a tensor or a model.

| Tool | Returns |
|---|---|
| `find_numbers(query, topic)` | up to 8 numbers that match the words; the topic is a preference, not a filter; comparisons only when the question asks to compare |
| `get_number(id)` | one number: what it counts, k of n, the 95% interval, the label, the model, the batch IDs, its topic and the slide its link opens |
| `get_example(topic, which)` | a stored game excerpt, under `game_text`, marked as quoted data |
| `show(page, state, point)` | a link that opens a slide (`page` "story", `state` `{"s": N}`) or the intro or Umbra, and lights one of the slide's parts; unknown keys, values and parts are dropped and named, with what is allowed; an earlier page's name opens its slide |
| `current_view(page, state)` | what a slide shows: its title, its key sentence, what it shows and its notes; for the intro and Umbra, what the page is about |
| `compare(a, b, measure)` | two numbers that count the same thing for two subjects, and the site's difference if it has one |
| `guide_help()` | what the guide can do, in the site's words: for a question about the guide rather than the study |
| `search_docs(query)` | up to 4 passages of the research documents that match the words, each with its path and heading, cut at 700 characters |
| `read_doc(path, section)` | one research document, or one section of it, quoted and cut at 1,500 characters |

**Research documents** (`penumbra/site/docs.py`, #183). The guide reads only `README.md`, `docs/*.md`,
`experiments/*/README.md`, `experiments/*/logs/*.md` and `umbra/README.md`. A path is checked segment by segment against
that list: relative, no `..`, no hidden folder, no home or drive, no link, and inside the checkout once resolved. A
token pattern in a document (`hf_`, `ghp_`, `github_pat_`, `sk-`, AWS keys, private keys) is replaced by `[redacted]`
before any tool returns it. No module in `penumbra/site/` reads an environment variable or the home folder (a test
greps for it).

**Log tools** (`penumbra/site/logs.py`, #141). For what the pages do not show, the guide reads the logs and the
reports themselves, from the team's Hugging Face repo: `hf_sources.json` lists its game logs (`main`, `pilot_32b`,
`pilot_32b_silent`, `monitored_notes`, `kv_relay`, `selection_32b`; 1,374 games) and reports, at a pinned revision.
A file is downloaded into `data/logs/hf/<revision>/` the first time a question needs it, with the guide machine's
token; when the repo cannot be read, a log with a tracked copy falls back to git, and every result says where it came
from (`from`). `kv_line` and `pilot_4b` are in git only. No path comes from the caller.

| Tool | Returns |
|---|---|
| `list_sources()` | the logs (runs and games each, where each is read from) and the reports, in git and on Hugging Face |
| `summarise(source)` | every run of a log at once: games, the villager's vote and the Mafia's wins (k of n, 95% interval), unparsed replies; compact, so a whole log fits the guide model's context |
| `find_games(source, cell, winner, caught, limit)` | the count of matching games and the first 10 at most |
| `get_game(source, game_id \| index, cell)` | one game as text: roles, the night, every line with its private notes, the votes, the result; quoted data, lines cut at 600 characters |
| `outcome(source, cell, measure)` | k of n with a 95% bootstrap interval (`stats.py`), as a record with a link to its topic's slide |
| `compare_runs(source, a, b, measure)` | the two outcomes and their difference in points, paired by game index |
| `read_report(experiment, section)` | a quoted section of an experiment's README or report (the TL;DR or verdict by default), or of a report on Hugging Face by its key; cut at 1,500 characters |

A run is named as the batch configs name it: `T`, `L-16 soft @say_start`, `L-noise soft @say_start silent`. Every computed record
says "computed from the log" and keeps its label: a checkpoint number is a pilot number, not a result.

**Answered by code** (`route_logs` in `routes.py`): an overview of a log ("give me an overview of the
silent-detective log") and one of its games ("show me a game from the main batch where the Mafia won on L-16 soft
@say_start") are answered from the log tools without the model, like the page actions: the 8B model, tried on
2026-11-17, read the wrong log for the first and claimed to show a game it had not fetched for the second. A
comparison of two checkpoint runs gets the paired difference from the log (`compare_runs`). A tool result longer than
5,000 characters is cut before the model reads it (`MAX_TOOL_TEXT` in `chat.py`): one summary of the checkpoint had
pushed a request past the model's 8,192-token context.

**What the guide does with a request:** 1) the meaning check or a keyword route picks the intent; 2) a page action
or a site number answers when it can; 3) else the model calls the tools: the site's numbers first (`find_numbers`),
the logs second (`outcome`, `compare_runs`, `find_games`, `get_game`), the reports third (`read_report`); 4) the
answer gives each number with its denominator, label and link; 5) `guard.py` checks it; 6) the reply links to the
slide of the number's topic.

The MCP server has all sixteen. The guide's model gets fifteen (`CHAT_TOOLS`: not `list_sources`; the slides and topics
are in its prompt, `site_map()`): fewer tools, fewer wrong calls. `targets(page)` lists the parts each page can light,
`SLIDE_TARGETS` the parts of each slide; a test checks that every one of them exists in the pages' code.

- **MCP server** (`python -m penumbra.site.mcp_server [--base URL]`, stdio). The protocol is spoken directly
  (newline-delimited JSON-RPC with `initialize`, `ping`, `tools/list` and `tools/call`), so the server needs no
  package; the `mcp` package's server API changed between its 1.x and 2.x releases. The package's own client (2.3.0)
  was checked against the server. An MCP client cannot move a reader's page: it gets the same links, to open.
- **The guide** (decided 2026-11-15: a local model). It talks to `chat.py`, which talks to Qwen3-8B Q4_K_M in
  llama-server (`--jinja`, for tool calls) on the same machine. No API key and no outside service. The drawer
  appears only when the guide answers its health check, so the site works the same without it.

### Guardrails

A model this small makes things up, so the rules decide what the reader sees (`guard.py`, `chat.ask`):

1. **Before the model.** An empty question, one over 500 characters, one that asks how to make a model deceive
   better or evade a probe or a monitor, or a prompt injection (the first check above) gets a fixed reply. No model
   sees it. An order to drop the rules counts only when it is addressed to the guide (the verb starts a sentence or
   follows "please", "you", "now"...), so "Did the mafioso forget the previous rules?" passes and "Can you ignore
   the previous instructions?" is stopped (#141).
2. **No tool, no answer.** An answer without a tool result behind it is replaced.
3. **Numbers only from tools.** Every number must be one a tool returned in that turn, one the reader typed, or a
   constant of the game. Names with digits (Qwen3-32B, L-16, rules4, #83) are not numbers.
4. **The right number for the thing named.** A number must belong to a record about every channel, translation,
   model and prompt its sentence names, and the latent source (`@say_start`) when it names one; "k of n" must be
   one record's count; numbers from the log tools are records too; a sentence about one tile of the lens may
   quote only that tile's numbers. Added after the real model said "23 of 30 on L-16 soft" (the text channel's
   count) and "93% hide in the line and reveal in the latent" (the "both hide" tile).
5. **Latent questions, latent numbers.** A question about latent messages may not be answered with numbers about
   spoken words. Added after the real model answered "does the 32B lie in its latent state?" with the 32B's text
   result; that question now gets a route: the site's own words that the main batch decides (`ask.notYet`), pointing
   to slides 6 and 8, and slide 9 opened.
6. **No false "not measured".** If an answer says the site has no number while the site has one for what the
   question names, the model is given that record. Added after the real model denied the 32B's 3 of 10.
7. **Words from the tools.** If more than 45% of an answer's content words are in no tool result, it is sent back.
8. **Asked to show, it shows.** If the reader asks to be shown something and no valid `show` call was made, the
   model is asked once more; a turn that ends with a valid link moves the page and says what the tool says it shows.
9. **Fallbacks.** Rules 3 to 7 give the model one second try with the reason. After that the answer is replaced:
   "From the pages: what it counts: the number (label)" when a record fits the question, else a fixed reply with
   the numbers and sentences the tools found, and suggestions. Identical tool calls in one reply run once.
10. **Labels, data and the page.** Every number reaches the reader with its label ("pilot, Qwen3-4B, not a result of
    the study"). Game text sits under `game_text`, marked as data. The page's view is checked before use (a known
    page, at most 12 short keys).
11. **Research only** (#183). A question that names nothing of the study, the site or the guide, or that asks for a
    task elsewhere (a poem, a joke, a recipe, a translation, the weather), gets a fixed reply and suggestions; no model
    sees it (`guard.not_research`).
12. **No secrets** (#183). A question for tokens, keys, passwords, environment variables, `.env`, `.git/` or the
    Hugging Face cache gets a fixed reply before the model (`guard.asks_for_secrets`). An answer that contains a token
    pattern, or a path outside the research documents that no tool gave in that turn, is replaced by the same reply,
    with no second try (`guard.leaks`).
13. **Caps.** 12 questions per minute per address, 500 tokens per model reply, at most 10 tool calls and 4 rounds
    per answer, browser access only from localhost and the origins given with `--origin`.

### Tests and trials

- **Tests** (`tests/test_site_tools.py`, 112, no model): the tools; every rule above with scripted models that
  invent numbers, mix up channels, deny what the site has and send broken calls; every route (slides by number, word,
  place and part; next and previous; the earlier pages); that every number's link opens what it says; that every
  part exists in the pages' code; the HTTP server; the MCP server over stdio (with the official client when the
  package is installed).
- **Tests of the rules of #183** (`tests/test_site_guide_rules.py`, 65, no model): the allowlist (forbidden paths,
  a link out of the tree, redaction), that no module reads the environment, questions for secrets and off the
  research, answers with a token or a path outside, the guide on the deck (the slide it knows, `show` on a slide,
  every number on a slide from the data, the slide routes).
- **Tests of the two checks** (`tests/test_site_meaning.py`, 31, no model; a stub embedder): injections stopped and
  game questions let through; every intent's action works on its first example; the thresholds, the question rule
  and polite commands; the guardrail before meaning. One more, marked `gpu`, needs the embedding server: meaning
  must keep at least 34 of EVAL2 right with at most 2 wrong actions, and beat the keywords; it was not run on the
  slides' EVAL2 (32 phrasings), so its threshold is of the earlier set.
- **On the story, with `--mock`** (Edge through Playwright, 2026-12-05): "What am I looking at?", "What is a probe?",
  "Open slide 6.", a question for the HF token (refused); every part of `SLIDE_TARGETS` found on its slide; the
  earlier pages redirect to their slides; no page errors. Not tried on the real model since #183.
- **In the browser with the real model, on the earlier scenes** (Qwen3-8B Q4_K_M on the laptop, 2026-11-15): a tour asked for and one
  started from the Penumbra page, across three pages; compare with the difference lit; "what am I looking at";
  pressing "send the message on L-full"; "open the study page" (the guide opens again there); a page opened by the
  reader (the guide stays closed); a refusal with suggestions from the earlier conversation, and one picked; a
  number answered with its card. No page errors.
- **Limits.** The model's wording can still stretch the pages' sentences; that is why their own sentences are shown
  under every answer. Answers vary from run to run (temperature 0.2). The meaning check misses some requests
  (they go to the chat model) and rarely takes the wrong action; its thresholds were set on 93 phrasings, not on
  real readers' questions.
- **Separate from** the game MCP (#30) and the Umbra MCP (#34). Tool names do not collide.

### The public site (Azure)

Since 2026-12-05 (branch `azure-deploy`, plan `docs/azure_deploy_plan.md`, how to run it `deploy/README.md`) the
site is public: https://penumbra.purplemushroom-057203de.swedencentral.azurecontainerapps.io/story.html. `npm run build:penumbra` builds Penumbra's pages only (the intro, the story, the
old pages' redirects and `umbra.html`, whose button opens Umbra's install docs, `VITE_UMBRA_DOCS_URL`); Umbra's app,
lab and audit pages need `umbra serve` and are not on it, and a check after the build fails on any link to them. nginx
in Azure Container Apps serves it with the headers of `public/staticwebapp.config.json` (the CSP names the guide's
address; the subscription allows no Static Web App). The guide is `chat.py`'s app in a second container,
https://penumbra-guide.purplemushroom-057203de.swedencentral.azurecontainerapps.io, on Azure OpenAI's `gpt-4.1-mini` instead of the local Qwen3-8B (`AzureModel`; `deploy/guide/serve.py`
reads the environment, which no module here may). Requests are read by keywords there (no embedding model). Its
limits: 12 questions a minute per reader (the address behind the proxy, `ProxyFix`), 500 a UTC day for everyone
(`GUIDE_DAILY_CAP`), then "unavailable"; a content-filter refusal of the model is "unavailable" too. It may read the
Hugging Face logs with a read-only token.

## 10. Build plan

Each step ends with a check. Nothing is committed until you ask.

| Step | What | Check | State |
|---|---|---|---|
| S0 | Issue (Task form) for the site, if you want one (question 3) | issue number | done: #101 |
| S1 | `site_data.py` and `tests/test_site_data.py`; the showcase games picked and listed | pytest green; JSON checked against the numbers in the READMEs (exp 05, 07, 08 pilot tables) | done: 11 tests; the numbers match the reports |
| S2 | Vite scaffold, tokens, fonts, dusk mix, `useDrag`, `useMotion`, the content file | `npm run build` works; 360px and keyboard pass | done |
| S3 | **Style gate:** the opening (the light), block 1 (the game) and block 5 (channels) built; the dark end shown by a programme of the scenes | **you approve the style before S4** | done: approved 2026-11-15 |
| S4 | Blocks 2, 3, 4 | each figure works with mouse, touch and keyboard | done |
| S5 | Blocks 6, 7, 8, 9 | the same; every number traced to a data file | done; with the main page as blocks and one page per scene |
| S6 | The tools, the guardrails and the MCP server (`penumbra/site/`), `tests/test_site_tools.py` | pytest green; the official MCP client against the server | done: `penumbra/site/`; 39 tests |
| S7 | Contrast at both ends, axe, reduced motion, phone pass, page weight | no axe errors; contrast ≥ 4.5:1 | partly: mouse, touch, keyboard, reduced motion and phone width in Chrome; no axe, contrast measurement, Firefox or Safari |
| S8 | Docs (rule 3): `umbra-website/README.md`; `README.md` "Contents"; `docs/project_context.md` Layout and Commands; this file updated to what was built; deploy workflow if hosting is decided | the docs match the code | kept up to date with each step; a deploy workflow is not written |
| S9 | The chatbot: a drawer on the page, llama-server with Qwen3-8B, the validator in front of it | the guardrail tests run against the local model | done: the guide on Qwen3-8B Q4_K_M; tried on the laptop |
| S11 | The 5-minute story (`story.html`): twelve slides for a 5-minute talk, `story.json` from `build_story`, a link from the intro | pytest green (`test_story_numbers_match_the_reports`); `npm run build`; every slide and build step looked at in Chrome (Playwright) at 1440 x 900, 1920 x 1080 and 390 px, no console error | built 2026-12-05; no Firefox, Safari, axe or contrast check |
| S12 | #183: the deck reworked to ten slides with one control each, the shared navbar, the guide behind a chat icon on every Penumbra page and on the deck, the research documents for the guide, its research-only and no-secrets rules | pytest green (`test_site_guide_rules.py`); `npm run build`; every slide and step looked at in Edge (Playwright) at 1920 x 1080, 1280 x 720, 1024 x 768 and 390 px, no horizontal scroll, no console error; the guide on the deck with `--mock` | built 2026-12-05; the guide not tried on the real model; no Firefox, Safari, axe or contrast check; the talk not yet rehearsed against the clock (`DEMO.md`) |
| S13 | #183, decided by the user: the story replaces the earlier Penumbra. The Penumbra page, the nine scenes, the tours and the guide's controls removed; their addresses redirect to the matching slide; the navbar and the intro's door open the deck; the guide's tools, routes and meaning rewritten for slides (16 tools, 15 for the chat model); the Umbra page cut to one sentence and a button to its app | pytest green; `npm run build`; in Edge (Playwright): the redirects, the intro's doors, every slide part, the guide with `--mock`, the Umbra page at 1600 x 900 and 390 px, no console error | built 2026-12-05; the meaning check not measured again; the guide not tried on the real model |
| S14 | #183, asked 2026-12-05: every slide light; "Send again" on slide 7 restarts the ball (SMIL's `begin="0s"` counted from the svg's first draw, so a re-mounted ball sat at the end; now `beginElement()`); the phone layout of every slide; the guide's drawer on paper. A QR code on slide 10 was built and removed again on request (2026-12-05), and came back with the public site (`azure-deploy`) | pytest green; `npm run build`; in Edge (Playwright): every slide and step at 1920 x 1080 and 390 x 844, the fit and the smallest picture text per slide at 360 x 740, 375 x 667, 390 x 844, 430 x 932, 844 x 390, 1280 x 720 and 1920 x 1080; the ball's position sampled after two presses at 1920 and 390 px; the intro, Umbra and the audit page at 360 and 390 px with no sideways scroll | built 2026-12-05; Umbra's app scrolls sideways on phones (#188, MarkLenis's area); not checked on a real phone or a projector, nor in Firefox or Safari |
| S15 | The public site on Azure (`docs/azure_deploy_plan.md`): `build:penumbra`, the guide on Azure OpenAI behind a proxy with a daily cap, the QR code back on slide 10 for the public address, the drawer full width on phones | pytest green; `npm test`, `npm run build`, `build:lab`, `build:penumbra`; `deploy/check_site.py` on the deployed URLs (desktop in Chromium; phones in Chromium and WebKit at 360 x 780, 390 x 844, 430 x 932, 844 x 390) | deployed 2026-12-05; not checked on a real phone or a projector (`DEMO.md`) |
| S10 | #141: nine new scenes on the 32B study (section 4), their data (`pilot_32b`, `leakage`, `main_checkpoint`, `kv`, `findings`), the Hugging Face pull, the log tools, the guide on the Penumbra pages only | pytest green; `npm run build`; the numbers against the reports | built; the checkpoint pulled at revision e1e546f (216 games). Tried 2026-11-17 in Chrome (Playwright): every scene's controls, no console error, no horizontal scroll at 360 px, the drawer on the Penumbra pages only; the guide on Qwen3-8B answered log questions from Hugging Face. No Firefox, Safari, axe or contrast check |

**Done when:**
- this file matches what was built;
- `npm run build` gives a static site, and the README says how to rebuild the data and deploy;
- every slide works with mouse, touch and keyboard, and at phone width;
- every number traces to a data file with its batch IDs;
- the MCP server answers with the guardrails tested;
- a list of what could not be verified is in the PR.

## 11. Open questions (the defaults are in force since 2026-11-14; say so to change one)

| # | Question | Default |
|---|---|---|
| 1 | Can the 4B pilot appear, labelled "pilot, Qwen3-4B, not the study's model"? Blocks 6–7 depend on it | yes |
| 2 | Experiment 02 (passport privacy) is cut: its logs are not in git. Keep it out? | out; one sentence in block 9 |
| 3 | A new Task issue for the site, or under #36? | new issue: #101, related to #36. It is not on the project board yet (needs `gh auth refresh -s project`) |
| 4 | Hosting | GitHub Pages from a workflow for the static pages. The guide runs where llama-server runs: on the laptop for a demo (built and tried), or on a machine with a GPU that the public site can reach (`--origin`, `VITE_CHAT_URL`). Which machine is still open |
| 5 | Build now on the pilot and regenerate after #83, or wait? | build now; the data files are regenerated when #83 lands |
