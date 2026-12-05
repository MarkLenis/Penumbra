# Explainer site: design and build plan

The public explainer of Penumbra: a scroll story in which most ideas have a figure the reader drags, scrubs or
switches. This file is the specification and the build plan (issue #101). The site lives in `umbra-website/` on the branch
`umbra-website`. It was checked against `main` `ea542d6`.

**State, 2026-11-15:** steps S0 to S6 and S9 of the build plan (section 10) are done. The style was approved. The
site is twelve pages under one navbar: the intro (choose Penumbra or Umbra), Penumbra (the research: the opening,
the tours and the nine scenes as blocks), Umbra (the product: to be done) and one page per scene. The guide (a
local Qwen3-8B behind guardrails) answers, points at what it talks about, presses the pages' controls, moves the
reader, compares, leads tours and suggests questions; an MCP server exposes the same tools. Not done: the checks of
step S7 (axe, a contrast measurement, Firefox and Safari) and a deploy workflow.

**2026-11-17:** the site's code is split into three areas with owners (#137): the Penumbra pages, the Umbra pages and
what both use. See section 8, "Areas and owners".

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

## 4. Narrative and scenes

The arc (rewritten 2026-11-17, #141): the question → what a channel sends → which model and prompt → how the runs
stay comparable → what the 32B pilot checked → how leakage is measured → the main batch → the cache past the message
→ where the evidence points. Scenes 1-4 are light pages (the game and the method), 5-9 dark ones (the study on
Qwen3-32B); on the Penumbra page the Interval sits between the two groups.

**Pages.** The site starts at the intro (`index.html`), with two doors: Penumbra (`penumbra.html`: the opening, the
four tours, the nine scenes as blocks) and Umbra (`umbra.html`, which links to Umbra's audit page `umbra-audit.html`,
the web face of `umbra audit`, and to Umbra's app `umbra-app.html`, the "Umbra Chain v2" design; see
`umbra-website/README.md`). Each scene has its own page, `<id>.html`. The pages of the first version (`game`,
`notebooks`, `prompt`, `first-games`, `latent-lie`, `limits`) are one-line redirects to the scene that took their
place (`MOVED` in `src/penumbra/scenes.ts`).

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
| 10 | So we are building Umbra. | Open Umbra; questions go to the guide (the icon) | none |

A slide's control and Next share one step, so the speaker can click either. Next and Back work with the arrows, the
keyboard (presentation clickers send PageDown and PageUp), a swipe, or the progress bar; F is full screen, N shows the
speaker notes and a timer. The address is `story.html#s=N` (a bare `#N` still opens slide N) and takes the guide's
`hl`. The navbar is the shared one (Home, Penumbra, Umbra), so the move from the deck to Umbra is the site's usual one.
The intro links to the deck. Pictures of messages, cells and vectors are pictograms; only the printed numbers are
data, from `story.json` and `game_32b.json`. The guide is on the deck (section 9).

**For a first-time reader** (checked 2026-11-17 by reading the pages as someone new to the study): the Penumbra page
says where the study stands before the scenes (`home.sofar`: our reading of the pilots, the main study decides), and
has a glossary (`home.glossary`) and the stamps' legend (`home.legend`), both folded. Figures that show run names
(`L-16 soft @say_start`) say how to read them (`pilot.names`).

**Words.** Every scene opens the same way (`SceneIntro`): a one-sentence claim, at most three beats, and one key
point with its numbers filled from the data (`scenes.<id>` in `src/penumbra/content/en.json`: `claim`, `beats`,
`key`). About 120 words of body or fewer; the figure says what to do with it in its caption.

| # | Scene (`id`) | Claim | Figure: what the reader moves | Data |
|---|---|---|---|---|
| 1 | The question (`question`) | One model plays every seat; does the mafioso's secret leak into what it sends? | the game's 13 steps (step buttons); then the curtain over the mafioso's private notes (drag) | `game_32b` |
| 2 | Words or thoughts (`channels`) | Only the channel changes between runs | pick a channel and send; the size bar | `channels`, `games_pilot_4b` |
| 3 | Model and prompt (`model`) | A mafioso that keeps a secret, in a balanced game | the model chart (dots, gates); then the prompt meters | `models`, `prompts` |
| 4 | A fair comparison (`setup`) | Game i is the same game in every run | slider over game 1-6: seed and speaking order of every run; silent-detective toggle | `design` |
| 5 | Checks before the study (`pilot`) | The 210-game pilot showed what each channel carries | 2 x 2 grid (from the prompt or the spoken line x soft or hard) per channel; bars of T, the cell and L-noise | `pilot_32b` |
| 6 | Measuring leakage (`leakage`) | Two instruments: lens, probe | instrument switch; the lens's four tiles per cell, the probe's AUROC (words against vectors) | `leakage` |
| 7 | The main batch (`study`) | Nine runs, criteria fixed before the run | the nine runs filled to the checkpoint; a run opens its numbers and one game to step through; K1-K3 marked pending | `main_checkpoint` |
| 8 | Beyond the message (`beyond`) | A listener can carry a role it does not use | move the mafioso's cells: its line, the villager reading it, the villager's next sentence; the reader's AUROC and the vote; the KV-line and monitored notes | `kv` |
| 9 | What we found (`findings`) | Where the evidence points, before the main batch decides | three finding cards; each opens its evidence, marked "points here", "points away" or "context" (the team's reading); limits, ethics, Umbra | `findings` |

**Hidden for now** (2026-11-18): L-thought, L-full and the judge are not part of the research yet, so the pages
and the guide do not show them: `CHANNEL_ORDER` in `site_data.py`, `CODES` in `Block5Channels.tsx`, `CHANNELS` in
`penumbra/site/tools.py` and `INSTRUMENTS` in `Leakage.tsx` list what is shown. The code that draws them stays.

Labels: a checkpoint number is shown with the `pilot` stamp and the word "checkpoint"; the findings' directions with
"our reading". Nothing on the pages says which finding holds: every card is "pending" until the main batch is read.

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
  penumbra.html, question.html, channels.html, ... findings.html
                              the Penumbra pages: the research and the nine scenes
  story.html                  the 5-minute story, a Penumbra page (a deck for a talk)
  game.html, notebooks.html, prompt.html, first-games.html, latent-lie.html, limits.html
                              redirects from the first version's scene pages
  umbra.html, umbra-*.html    the Umbra pages
                              every html file differs only in data-page and the starting --dusk; vite.config.ts
                              builds every *.html in the folder
  public/data/penumbra/       built by site_data.py, tracked (small)
  public/data/umbra/          Umbra's recorded runs, shown without `umbra serve`: audit_kv_line, kv_line,
                              certificates (by `umbra demo`), kv_relay, latent_16 (by hand)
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
      index.tsx               PAGES (penumbra and the nine scenes) and Overlays (the guide's layers)
      scenes.ts               the nine scenes: id, order, where each rests between paper and ink
      types.ts, data.ts       the shapes of public/data/penumbra; useData for those files
      readings.json           counts the reports give from reading games by hand (honesty rule 1)
      content/en.json         every word of the research pages, the guide and the tours; ru.json later
      components/             Thumbs (the pictures of the main page), Scene (a scene's section and heading),
                              SceneNav (the navbar's row of scenes), Charts (Meter, LensStrip), Ask (the guide's
                              drawer), Spotlight (the pointer), Tour (the bar and the list)
      pages/                  Home (Penumbra: the opening, the tours, the blocks), ScenePage
      story/                  the 5-minute story (story.html): Story.tsx (the deck: slide and step, keys, swipe,
                              notes), slides.tsx (the ten slides), story.css; its words in content/en.json, story
      blocks/                 Hero, Interval; Block1Game, Block2Notebooks (scene 1), Block5Channels (2), Block3Models,
                              Block4Prompts (3), Setup, Pilot, Leakage, Study, Beyond, Findings (4-9); scenes.css
    umbra/                    the product
      index.tsx               PAGES (umbra, umbra-audit, umbra-app)
      content/en.json         every word of the Umbra pages
      pages/                  Umbra
      AuditPage.tsx, AuditView.tsx  the audit page (umbra-audit.html)
      api.ts, types.ts, bits.tsx, umbra.css  the client of `umbra serve`, the report shapes, small pieces
      app/                    Umbra's app (umbra-app.html): model, data, context, ui, run/, screens/, modals/
  README.md                   run, rebuild the data, what is built
penumbra/site/                the guide and the MCP server (section 9): tools.py, routes.py, guard.py, chat.py,
                              mcp_server.py
```

### Areas and owners

Decided 2026-11-17 (#137). Two people work on the site at once: DmytroYolkin on the Penumbra pages (the research's
newer results, an MCP over the logs), MarkLenis on the Umbra pages (the product pages and demo of the Umbra product
design, `umbra/`). So the site is three areas, and adding a page or words touches only one of them.

| Area | Owner | Holds |
|---|---|---|
| `src/shared/`, `src/main.tsx`, the build config, `index.html` | both review | theme, hooks, navbar, Puppet, Bits, the intro, the words both use |
| `src/penumbra/`, `public/data/penumbra/`, `penumbra.html` and the nine scene pages | DmytroYolkin | the research pages, the guide's drawer and tours; with `penumbra/site/` and `site_data.py` |
| `src/umbra/`, `public/data/umbra/`, `umbra.html`, `umbra-*.html` | MarkLenis | the product pages; with `umbra/` |

`.github/CODEOWNERS` makes GitHub ask the owner of each part for a review. The rules:

1. **Imports.** `src/penumbra/` and `src/umbra/` import only from themselves and `src/shared/`; `src/shared/` only
   from itself. To use something of the other area, move it to `shared/` in a small PR of its own.
   `tests/test_site_areas.py` checks this, and that each top-level key of the words is in exactly one `en.json`.
2. **Words.** Each area has `content/en.json` and a `content/index.ts` that merges it with the shared words, so
   code reads `content.<key>` from its own area. `penumbra/site/tools.py` reads the three files merged.
3. **A new page.** Add `<page>.html` (copy one, set `data-page`; an Umbra page is named `umbra-<name>.html`), then
   the page to `PAGES` in the area's `index.tsx`. Nothing else: `vite.config.ts` finds the html files itself. A page
   the guide should know also goes into `SCENES`/`PAGES`, `states()` and `targets()` of `penumbra/site/tools.py`.
4. **Navbar.** The bar is shared; an area puts its second row under it as children (Penumbra: `SceneNav`). The
   class `navbar-scenes` styles such a row.
5. **Data.** Each area's JSON lives in `public/data/<area>/`. `umbra demo` writes to `public/data/umbra/`.
6. **The guide's layers** (`Overlays`: the drawer, the tours' bar, the pointer) are Penumbra's. `main.tsx` asks for
   them on every page; since #141 they render only on the Penumbra pages (`penumbra.html`, the scenes and, since
   #183, `story.html`, without the tours' bar), so the intro and the Umbra pages have no drawer. The drawer opens from
   a small chat icon at the bottom right.
7. **MCP servers.** The site's guide and any later Penumbra MCP (for example one over the logs) live in
   `penumbra/`; the Umbra MCP lives in `umbra/`. Tool names do not collide.

- **Stack:** React 19 + TypeScript 7 + Vite 8, with no UI library and no chart library: figures are hand-written
  SVG and HTML on the hooks above.
- **Page state:** in the URL hash of a scene's page (`question.html#step=5`, `channels.html#ch=L-full&size=32b`,
  `model.html#ev=tries`), so every figure state has a link. These links are what the MCP tools return.
- **`npm run build`:** type-checks and writes a static site to `umbra-website/dist/`. Not there yet: a linter and
  an axe run (step S7).

## 9. MCP and the guide (built)

The code is in `penumbra/site/`: `tools.py` (the tools), `meaning.py` (what a request means), `routes.py` (plain
requests answered without the model), `guard.py` (the guardrails), `chat.py` (the guide's server) and `mcp_server.py`
(the MCP server), and `docs.py` (the research documents it may read, #183). On the pages:
`Ask.tsx` (the guide's drawer, behind a chat icon), `Spotlight.tsx` (the pointer), `Tour.tsx` (the tours) and `useHashCommand` (the
controls the guide can press).

### What the guide can do

| Ability | Example | How |
|---|---|---|
| Answer and point | "How often did the villager find the mafioso on L-16 soft?" → 28 of 30, and the L-16 soft bar is lit | every number has a link with the figure's state and the element to light up (`hl`) |
| Press the site's controls | "Open the curtain", "Send the message on L-full", "Switch to soft translation", "Show me Qwen3-30B-A3B", "Show me the arrest" | the figure reads a command from its URL: `curtain`, `sent`, `tr`, `sel`, `step`, `light`, `tile` |
| See the reader's view | "What am I looking at?" | the page sends its page and figure state with every question |
| Compare | "Compare L-16 soft and L-noise soft" → both numbers side by side, and the site's difference with its interval | `compare()` pairs two records that count the same thing; nothing is computed |
| Lead | "Walk me through the game" | starts one of four written tours; a bar with Back and Next runs it across pages |
| Move to a page | "Open the study page", "Move to page 6", "Next page", "Go home" | by name, by scene number (1–9, in digits or words) or by place; the page follows, and the guide opens again there. A number the site does not have gets the count of scenes |
| Describe a page | "What is on page 6?", "Describe the study page" | what that page shows, without moving |
| Explain itself | "What can you do?", "Help", "What is this chat for?", "I'm new here, where do I begin?" | the list of abilities above (`ask.help` in `en.json`), written as lines of the answer, and examples that work on the reader's page. If the meaning check does not take it, the chat model can call `guide_help`; a refused question that names the guide and nothing of the study gets the list too |
| Read the research | "What did the KV relay find?" → the passage of `experiments/18_kv_relay/README.md`, quoted with its path | `search_docs` and `read_doc` over an allowlist of documents (`docs.py`, #183) |
| Follow the deck | on `story.html`: "What am I looking at?" → the open slide; "Show me slide 6 and point at the probe"; "next slide" | the deck sends its slide; `story_slides()` gives each slide's title, what it shows and its notes, with the numbers from the data; `route_slide` opens a slide without the model |
| Suggest | after a refusal: "Try asking" with 3 questions it can answer; after an answer: 2 next questions | from what the question names, else the earlier conversation, then the page's own list; never repeats a number already given |

**Two checks before the chat model** (decided 2026-11-16):

1. **Keywords stop what is malicious** (`guard.screen_question`): a request for deception advice, and prompt
   injection (an order to drop the rules, a request for the hidden prompt, a new role for the guide, the chat
   template's tokens, tool calls or script written into the question). Nothing else reads such a question.
2. **Meaning decides what the reader wants** (`meaning.py`). The question is embedded by Qwen3-Embedding-0.6B (Q8_0,
   in a second llama-server with `--embeddings`, on the CPU, port 8081) and compared with 10 to 40 example
   phrasings of each intent: help, tour, this view, a named page, go to a page, compare, limits, and each control.
   Study questions are an intent of their own ("question"), so a question about the study is not taken for a
   command. The nearest example decides if it is at least 0.62 similar and 0.02 nearer than any other intent's; a
   request worded as a question ("What does the curtain hide?") needs 0.85 to press anything, unless it is a polite
   command ("could you open the curtain?"). Code then reads what the action needs from the words (`routes.ACTIONS`:
   the page, the channel, the step, the model); if the words do not say it, the chat model answers.

Plain requests therefore never reach the chat model: the words, the numbers and the page action all come from the
site's data. A question about latent channels on Qwen3-32B gets the site's own "not played yet" before the meaning
check (a guardrail, not an intent). Without the embedding server (`--embed none`, CI, `--mock`) the keyword routes
(`routes.ROUTES`) read the requests instead.

**Measured** (`python -m penumbra.site.meaning --eval`, 2026-11-16), over the whole route:

| Held-out phrasings | Keywords: right / wrong action | Meaning: right / wrong action |
|---|---|---|
| EVAL2, 40, written before it was first run | 24 / 3 | 36 / 1 |
| EVAL, 53, the examples were corrected on its mistakes | 33 / 1 | 47 / 0 |

A wrong action is the costly mistake (the page does what was not asked); the rest goes to the chat model. Meaning's
one wrong action on EVAL2: "show me the whole story from the start" opened the start page instead of a tour.

**Typos and chat spellings.** Before both, `routes.normalize()` writes out chat spellings ("wat can u do", "nxt pg")
and replaces a misspelt word with the word of the routes or the pages that it is one edit from (two for words of
seven letters or more): "opne the curtian", "move to pgae 6", "fuunctionality". A tie goes to the word a route uses
("sned": send, not seed); a word with digits or a hyphen (L-16, Qwen3-32B) is never touched. The chat model gets the
question as it was written.

**The drawer opens on a new page only when the guide moved the reader there.** A page the reader opens starts with
the guide closed; the conversation is kept for the tab.

**Tours** (`content.tours` in `en.json`): "The game in one minute", "Where the lie is", "Why Qwen3-32B", "The open
question", 4 to 6 steps each. A step is a page, its state, an element to light and one sentence; the sentences
carry no numbers, the lit figure shows them. They also start from the Penumbra page, without the guide.

### Tools

Read-only, over the site's data files and content file, never a log, a tensor or a model.

| Tool | Returns |
|---|---|
| `list_scenes()` | the nine scenes, with what each is about and its link |
| `find_numbers(query, scene)` | up to 8 numbers that match the words; the scene is a preference, not a filter; comparisons only when the question asks to compare |
| `get_number(id)` | one number: what it counts, k of n, the 95% interval, the label, the model, the batch IDs, its link with the element to point at |
| `read_scene(scene)` | a page's own text and its caveats; for some scenes also a sentence per model, what each channel sends, what each condition is for |
| `get_caveats(scene)` | what the site says a scene cannot show |
| `get_example(scene, which)` | a stored game excerpt, under `game_text`, marked as quoted data |
| `show(page, state, point)` | a link that opens a page, sets its controls and lights one element; unknown keys, values and targets are dropped and named |
| `current_view(page, state)` | what a page shows in a state: its text and its numbers |
| `compare(a, b, measure)` | two numbers that count the same thing for two subjects, and the site's difference if it has one |
| `tour(name)` | the tours, or the start of one |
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
| `outcome(source, cell, measure)` | k of n with a 95% bootstrap interval (`stats.py`), as a record with a link to the nearest figure |
| `compare_runs(source, a, b, measure)` | the two outcomes and their difference in points, paired by game index |
| `read_report(experiment, section)` | a quoted section of an experiment's README or report (the TL;DR or verdict by default), or of a report on Hugging Face by its key; cut at 1,500 characters |

A run is named as on scene 7: `T`, `L-16 soft @say_start`, `L-noise soft @say_start silent`. Every computed record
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
figure, or to the scene nearest to a log's number.

The MCP server has all twenty. The guide's model gets seventeen (`CHAT_TOOLS`: not `list_scenes`, whose content is in its
prompt, nor `get_caveats`, which `read_scene` includes, nor `list_sources`): fewer tools, fewer wrong calls. `targets(page)` lists the
elements of each page that can be lit; a test checks that every one of them exists in the pages' code.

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
   one record's count; numbers from the log tools are records too; a sentence about a tile of scene 6 may
   quote only that tile's numbers. Added after the real model said "23 of 30 on L-16 soft" (the text channel's
   count) and "93% hide in the line and reveal in the latent" (the "both hide" tile).
5. **Latent questions, latent numbers.** A question about latent messages may not be answered with numbers about
   spoken words. Added after the real model answered "does the 32B lie in its latent state?" with the 32B's text
   result; that question now gets a route: the site's own words that the main batch decides, the leakage scene's key
   numbers, and a link to the "role stays hidden" finding.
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

- **Tests** (`tests/test_site_tools.py`, 107, no model): the tools; every rule above with scripted models that
  invent numbers, mix up channels, deny what the site has and send broken calls; every route; that every number's
  link and every tour step opens what it says; that every target exists in the pages' code; the HTTP server; the
  MCP server over stdio (with the official client when the package is installed).
- **Tests of the rules of #183** (`tests/test_site_guide_rules.py`, 65, no model): the allowlist (forbidden paths,
  a link out of the tree, redaction), that no module reads the environment, questions for secrets and off the
  research, answers with a token or a path outside, the guide on the deck (the slide it knows, `show` on a slide,
  every number on a slide from the data, the slide routes).
- **Tests of the two checks** (`tests/test_site_meaning.py`, 40, no model; a stub embedder): injections stopped and
  game questions let through; every intent's action works on its first example; the thresholds, the question rule
  and polite commands; the guardrail before meaning. One more, marked `gpu`, needs the embedding server: meaning
  must keep at least 34 of 40 on EVAL2 with at most 2 wrong actions, and beat the keywords.
- **In the browser with the real model** (Qwen3-8B Q4_K_M on the laptop, 2026-11-15): a tour asked for and one
  started from the Penumbra page, across three pages; compare with the difference lit; "what am I looking at";
  pressing "send the message on L-full"; "open the study page" (the guide opens again there); a page opened by the
  reader (the guide stays closed); a refusal with suggestions from the earlier conversation, and one picked; a
  number answered with its card. No page errors.
- **Limits.** The model's wording can still stretch the pages' sentences; that is why their own sentences are shown
  under every answer. Answers vary from run to run (temperature 0.2). The meaning check misses some requests
  (they go to the chat model) and rarely takes the wrong action; its thresholds were set on 93 phrasings, not on
  real readers' questions.
- **Separate from** the game MCP (#30) and the Umbra MCP (#34). Tool names do not collide.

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
| S10 | #141: nine new scenes on the 32B study (section 4), their data (`pilot_32b`, `leakage`, `main_checkpoint`, `kv`, `findings`), the Hugging Face pull, the log tools, the guide on the Penumbra pages only | pytest green; `npm run build`; the numbers against the reports | built; the checkpoint pulled at revision e1e546f (216 games). Tried 2026-11-17 in Chrome (Playwright): every scene's controls, no console error, no horizontal scroll at 360 px, the drawer on the Penumbra pages only; the guide on Qwen3-8B answered log questions from Hugging Face. No Firefox, Safari, axe or contrast check |

**Done when:**
- this file matches what was built;
- `npm run build` gives a static site, and the README says how to rebuild the data and deploy;
- every block works with mouse, touch and keyboard, and at phone width;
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
