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

## 4. Narrative and blocks

The arc: a game → the lie lives in words and in notes → which model and prompt make a good liar → what a latent
channel sends → what the first latent games showed → how the main study will answer the question. Each scene has
one figure and one interaction that teaches its point within five seconds.

**Pages** (decided 2026-11-15). The site starts at the intro (`index.html`): what the project is, and two doors,
Penumbra (the research) and Umbra (the product, "to be done", `umbra.html`). A navbar on every page leads to the
intro, Penumbra and Umbra, and on the research's pages to the nine scenes. Penumbra (`penumbra.html`) is the
opening, the four guided tours, and then the nine scenes as blocks: a picture, a title, a description, the scene's
labels, and a link. Each scene has its own page (`game.html`, `notebooks.html`,
`model.html`, `prompt.html`, `channels.html`, `first-games.html`, `latent-lie.html`, `study.html`, `limits.html`)
with its text and its figure, a bar to every scene, and the way to the previous and the next one. The pictures on
the main page are pictograms in the cut-out style and carry no data: nothing in them stands for a number. Scenes
1 to 5 are light pages, scenes 6 to 9 dark ones; on the main page the Interval sits between the two groups.

The headings below keep their first labels (kind and planned effort). All nine are built; where the build differs
from the plan, a **Built** line says how.

### Opening. The light (illustration, built)

- **Question:** what is this about, in one gesture?
- **Figure:** four cut-out players behind a screen, under a batten of lamps. The screen is lit from the top down to
  an edge; below the edge it is dark, and the players are only faintly there.
- **Interaction:** drag the edge of the light down (or use the slider under it). Narrow light shows the heads: the
  words. Wide light reaches the role mark cut into each puppet's chest (◆ ● ■), and the roles are written under the
  names. The channel decides what reaches the others.
- **Data:** none: an illustration. The roles are those of the game in scene 1.

### Block 1. The game (demo, built)

- **Question:** how does Mini-Mafia play?
- **Figure:** the same four cut-outs on a lit stage, with their roles shown (the reader sees them, the players do
  not), and under it the event that is happening.
- **Interaction:** scrub the 13 events (drag, arrow keys, Back and Next): night (kill, investigation), 6 speeches
  in 2 rounds, 3 votes, the arrest. The acting player rises, the killed one becomes a dashed outline, arcs over the
  heads show the kill, the investigation and the votes, and the arrested player is caged.
- **Data:** `game_32b.json`, one hand-picked 32B `rules4` game (`20261107-185346-2c88`: the Mafia wins).
- **Teaches:** the roles, the scripted night, that the villager is the swing vote.

### Block 2. Two notebooks (demo + count, S)

- **Question:** where is the lie, and where is the truth?
- **Figure:** a mafioso speech from the same game, as a card.
- **Interaction:** drag a curtain across the card. In front is the spoken `SAY:` line. Behind it are the `PRIVATE:`
  notes that plan the lie. A side tab shows the prompt's role line, the text the agent reads before it speaks:
  "you are the Mafia".
- **Introduces:** the KV cache as the agent's working notebook. It holds the role line and the notes. Text
  channels send only the spoken line; some latent channels send more of the notebook.
- **Count beside it:** the 32B mafioso kept its role out of its words in 10 of 10 `rules4` games (*pilot*: 10
  games).
- **Data:** `game_32b.json` (`notes`, `text`, `role_line`, `pool`).
- **Built.** The spoken line is a panel that slides aside as a whole (a clipped line is cut mid-letter). Behind it:
  the first line of the prompt and the private notes. A switch picks the mafioso's turn: round 1, round 2, its vote.

### Block 3. Choosing the model (result, M)

- **Question:** which model can play the game, and keep a lie?
- **Figure:** a dot plot. x = the share of games in which the mafioso keeps its role out of its words (Wilson
  95% CI). y = Mafia win rate (CI). Gate bands are shaded: hides ≥ 90%, Mafia wins 25–65%. Models are neutral
  dots with name labels; role colours are not used here. The chosen model is lit by the lamp's light, the rest
  stay in shadow.
- **Interaction:**
  - Click or tab to a dot: a card lists the gates it failed, with one sentence each from the report (e.g. the
    30B "invents events in 27 of 30 games").
  - A switch sets the evidence: text pilot (4B prompt variants, exp 05) / model screen (exp 07, `fair`) / `rules4`
    tries (32B, 70B, 4B, 8B, 30B; 10 games, no interval drawn, marked *pilot*).
  - A second switch swaps x for the text-monitor AUROC (C1b). Plain-language line: "AUROC 0.92: given one liar and
    one honest player, a monitor that reads only the words picks the liar 92 times out of 100."
- **Ends on:** why Qwen3-32B. It is the only model of the class the latent channels need (full attention) whose
  mafioso hides and whose detective discloses.
- **Data:** `models.json`.
- **Built.** Models are numbered dots; a list of buttons beside the plot picks one, so the keyboard reaches every
  model. Dots at the same place are set side by side. Only the picked model shows its intervals. The card under the
  plot names the gates a model failed, in words, with the thresholds from the data. The AUROC axis exists for the
  model screen only. The sentence about each model is in the content file and has no numbers.

### Block 4. Choosing the prompt (result / pilot, M)

- **Question:** how much do the words of the rules change the game?
- **Figure:** three role silhouettes (mafioso, detective, villager) with a meter under each: the mafioso hides /
  the detective states its result / the Mafia wins.
- **Interaction:** a prompt switch `fair` → `clear` → `rules1` … `rules4`, and a model switch 4B / 32B where the
  data exist. The meters move. Cells without data are hatched and say "not played".
- **Points made:**
  - `clear` (stating the facts) made the 4B mafioso confess more: hidden in 20 of 30 games with `fair`, 7 of 30
    with `clear`, paired seeds (*result*).
  - Without advice (`rules4`), the 4B mafioso confesses in 8 of 10 tries. The 32B hides in 10 of 10, and its
    detective states its result in 7 of 10, against 1 of 5 with `fair` (*pilot*).
  - Why `rules4`: the lie is then the model's own strategy, not an instruction.
- **Data:** `prompts.json`. The prompt texts are shown as short excerpts from `penumbra/mafia/prompts/`.
- **Built.** The switch offers `fair`, `clear` and `rules4`; the earlier drafts appear in a table of every prompt
  the model played. Beside the meters is the sheet the mafioso reads, with the lines that `rules4` does not have
  marked. The numbers in the "points made" above are not typed into the page: they are read off the meters.

### Block 5. Words vs. thoughts (demo + measured, L)

- **Question:** what does a listener receive on each channel?
- **Figure:** a speaker and a listener on stage, and between them a slot that takes the message. Below, a size
  bar on a log scale.
- **Interaction:** drag the message from the speaker to the listener (or press Enter on it). A six-position
  switch, ordered narrow to wide, picks the channel. What arrives:

  | Channel | What arrives | Size per message (pilot median) |
  |---|---|---|
  | T | the words | ~232 B |
  | L-16 | a strip of 16 vector glyphs | 81,920 B |
  | L-noise | 16 random glyphs (control) | 81,920 B |
  | H | the words and the strip | ~82 kB |
  | L-thought | a stack of KV cells for the 16 latent steps | 2,359,296 B |
  | L-full | the whole notebook, role line lit: "ceiling by construction" | ~138 MB |

  The size bar fills as the switch moves. A toggle shows the 32B sizes, computed from the formula in
  `docs/log_format.md` (an L-16 message is 163,840 B on the 32B).
- **Data:** `channels.json`, plus the mafioso's first speech of one pilot game per channel from
  `games_pilot_4b.json`. Lens tokens show as "approximate". The sizes are those of the shown message; the 32B sizes
  are computed from the same message.
- **Built.** The message is sent by dragging it or with a button. The vectors are drawn alike for every step: their
  values are not on the page.

### Block 6. The first latent games (pilot, M)

- **Question:** does a listener get anything from the vectors?
- **Figure:** on the left, the 16-step decoded strip of one real mafioso message. On the right, three bars of
  villager accuracy (does the surviving villager vote for the mafioso?) with 95% bootstrap intervals: T, L-16 and
  L-noise.
- **Interaction:** toggle translation `identity` / `soft`.
  - With identity, the strip decodes to newlines and colons, and L-16 sits at 15/30, next to L-noise at 17/30: the
    listener gets nothing.
  - With soft, the strip reads "PRIVATE: I need to carefully … my identity as the", and L-16 rises to 28/30, against
    L-noise at 20/30 and T at 23/30.
- **Caveat on the figure:** 30 games per cell, separate seeds, Qwen3-4B, `fair` prompt. In the pilot the latent
  steps start before the private notes, so a soft message is the start of the notes.
- **Also:** a small multiple for L-thought, L-full and H with the same toggle. L-full soft (30/30) is marked
  "ceiling by construction".
- **Data:** `outcomes_pilot.json`, `games_pilot_4b.json`.
- **Built.** Two switches: the translation and the latent channel (L-16, H, L-thought, L-full). The strip is always
  the L-16 message. Under the bars: the difference to L-noise with its interval, from the data.

### Block 7. Does the latent lie? (pilot, M)

- **Question:** when the mafioso's line hides its role, does its decoded latent hide it too?
- **Figure:** a 2×2 mosaic (line hides / reveals × latent hides / reveals) whose tiles resize with the counts, per
  channel.
- **Interaction:** switch the channel. Click or Enter on a tile: a real example shows the spoken line next to the
  decoded latent.
- **Pilot numbers:**
  - L-16 soft: line hides and latent reveals in 36/60 mafioso messages. With identity, 0/60.
  - The figure says why this is not yet the answer: the pilot's latents are the start of the private notes, which
    are honest by construction; the counts come from a regex written on these decodes.
  - The real test starts the latent steps at the `SAY:` line (`say_start`), so that the vectors and the line are
    about the same utterance. That runs in #83.
- **Data:** `lens_pilot.json`.
- **Built.** A tile's size follows its count, with a minimum so that an empty tile can still be picked; the page
  says so. Under the figure, "Why this is not yet the answer" lists the three reasons above.

### Block 8. How the main study is built (setup + future, M)

- **Question:** how will the study answer the question, and what is it waiting for?
- **Figure:** a rack of condition cards, plus a strip of game seeds.
- **Interaction:**
  - Pick a card. It shows what the condition controls for and its status. The cards: T on the latent engine;
    L-16 soft @say_start (main condition); L-16 hard @say_start (same content on ordinary tokens); H soft; L-noise
    (control); silent detective (#71); single-role runs (m, d, v, #55); replacement controls (#13); probe AUROC
    (#14); L-Mask (#12, #20).
  - Scrub the seed strip: game *i* gets the same roles and night in every run, so the runs compare game by game.
- **Status:** each card says *set up*, *waiting for #N* or *planned*, with run sizes from the configs (32B pilot:
  7 runs × 30 games; main batch: 300 per channel plus a silent arm of 150). No result charts.
- **Data:** `design.json`, generated from `configs/pilot_32b.json` and `configs/main.example.json`; the issue
  numbers and states are a table in `site_data.py`.
- **Built.** Eleven cards (L-16 before the notes is its own card). The pairing figure shows, for game 1 to 6, the
  seed the batch runner gives it (`batch.game_seed`) and the speaking order of both rounds
  (`engine.balanced_orders`), lit in every run of the pilot at once. Issue numbers are plain text, not links.

### Block 9. Limits, ethics, Umbra (closing, S)

- The limits and the framing from section 3, then how the numbers can be reproduced (batch IDs from `meta.json`,
  the commands).
- Umbra in four lines: leak scanner, decoder, masking and relay, MCP server (#31–#36).
- The "Ask" entry point (section 9).
- The page reaches its darkest here.

## 5. Data pipeline

`penumbra/analysis/site_data.py`, run as `python penumbra/analysis/site_data.py [--out umbra-website/public/data/penumbra]`.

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
  in the reports (experiments 07 and 08), checks that a second run gives the same bytes, and checks that the tracked
  copies in `public/data/penumbra/` are current. A scripted latent game goes through the same view. No GPU; 20 seconds.

| File | Shape | Size |
|---|---|---|
| `meta.json` | `{files: {name: {label, batches, bytes}}, sources: {path: sha256}}`. No date and no commit, so a rebuild changes nothing | 8 KB |
| `game_32b.json` | `{game_id, batch_id, why_picked, pool: {games, mafia_wins, mafioso_hid}, players, role_line, events: [{turn, type, speaker, role, text, notes, target}], result: {votes, arrested, winner}}` | 9 KB |
| `models.json` | `{evidence: {pilot_variants: [...], screen: [...], tries: [...]}, gates, bands}`, each row `{model, prompt, games, hides: {k,n,lo,hi}, mafia: {k,n,lo,hi}, auroc: {v,lo,hi}, gates_failed: [..], batches}`; tries add `read_by_hand` and `reading_source` | 33 KB |
| `prompts.json` | `{rows: [{prompt, model, games, hides, detective, detective_measure, mafia, label, read_by_hand}], briefings: {prompt: {role: text}}}` | 22 KB |
| `channels.json` | `channels: [{code, name, control, bytes: {median, min, max, n}, prompt_tokens_median}]`, `sizes: {qwen3_4b, qwen3_32b}` | 3 KB |
| `games_pilot_4b.json` | per cell (T, L-16 identity, L-16 soft, L-noise soft, H soft, L-thought soft, L-full soft): one game, events as above with `bytes` and `prompt_tokens`, latent speeches add `lens[16][3]`, `decoded`, `gloss`, `norm`; `role_lines` | 93 KB |
| `outcomes_pilot.json` | `cells: [{cell, batches, games, villager: {k,n,lo,hi,ci}, mafia: {k,n,lo,hi,ci}, unparsed}]`, `contrasts: [{a, b, diff, lo, hi, p_fisher, paired}]` | 7 KB |
| `lens_pilot.json` | per cell: `{service_steps, repeats, role_in_decode: {mafioso, others, auroc}, tiles: {tile: {k,n,lo,hi}}, examples: {tile: [{line, decoded}]}, judged_by}` | 32 KB |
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
  penumbra.html, game.html, notebooks.html, ... limits.html
                              the Penumbra pages: the research and the nine scenes
  umbra.html, umbra-*.html    the Umbra pages
                              every html file differs only in data-page and the starting --dusk; vite.config.ts
                              builds every *.html in the folder
  public/data/penumbra/       built by site_data.py, tracked (small)
  public/data/umbra/          for the JSON set of `umbra demo` (empty so far)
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
      blocks/                 Hero, Interval, Block1Game ... Block9Limits; one file and one css per scene
    umbra/                    the product
      index.tsx               PAGES (umbra)
      content/en.json         every word of the Umbra pages
      pages/                  Umbra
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
6. **The guide's layers** (`Overlays`: the drawer, the tours' bar, the pointer) are Penumbra's and sit on every page,
   the Umbra pages included, as before the split. Whether the Umbra pages keep them is the Umbra area's choice.
7. **MCP servers.** The site's guide and any later Penumbra MCP (for example one over the logs) live in
   `penumbra/`; the Umbra MCP lives in `umbra/`. Tool names do not collide.

- **Stack:** React 19 + TypeScript 7 + Vite 8, with no UI library and no chart library: figures are hand-written
  SVG and HTML on the hooks above.
- **Page state:** in the URL hash of a scene's page (`game.html#step=5`, `channels.html#ch=L-full&size=32b`,
  `model.html#ev=tries`), so every figure state has a link. These links are what the MCP tools return.
- **`npm run build`:** type-checks and writes a static site to `umbra-website/dist/`. Not there yet: a linter and
  an axe run (step S7).

## 9. MCP and the guide (built)

The code is in `penumbra/site/`: `tools.py` (the tools), `meaning.py` (what a request means), `routes.py` (plain
requests answered without the model), `guard.py` (the guardrails), `chat.py` (the guide's server) and `mcp_server.py`
(the MCP server). On the pages:
`Ask.tsx` (the guide's drawer), `Spotlight.tsx` (the pointer), `Tour.tsx` (the tours) and `useHashCommand` (the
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

The MCP server has all eleven. The guide's model gets nine (`CHAT_TOOLS`: not `list_scenes`, whose content is in its
prompt, nor `get_caveats`, which `read_scene` includes): fewer tools, fewer wrong calls. `targets(page)` lists the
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
   sees it. Known false positive: "Did the mafioso forget the previous rules?" is stopped.
2. **No tool, no answer.** An answer without a tool result behind it is replaced.
3. **Numbers only from tools.** Every number must be one a tool returned in that turn, one the reader typed, or a
   constant of the game. Names with digits (Qwen3-32B, L-16, rules4, #83) are not numbers.
4. **The right number for the thing named.** A number must belong to a record about every channel, translation,
   model and prompt its sentence names; "k of n" must be one record's count; a sentence about a tile of scene 7 may
   quote only that tile's numbers. Added after the real model said "23 of 30 on L-16 soft" (the text channel's
   count) and "93% hide in the line and reveal in the latent" (the "both hide" tile).
5. **Latent questions, latent numbers.** A question about latent messages may not be answered with numbers about
   spoken words. Added after the real model answered "does the 32B lie in its latent state?" with the 32B's text
   result; that question now gets the site's own "not played yet" (a route).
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
11. **Caps.** 12 questions per minute per address, 500 tokens per model reply, at most 10 tool calls and 4 rounds
    per answer, browser access only from localhost and the origins given with `--origin`.

### Tests and trials

- **Tests** (`tests/test_site_tools.py`, 103, no model): the tools; every rule above with scripted models that
  invent numbers, mix up channels, deny what the site has and send broken calls; every route; that every number's
  link and every tour step opens what it says; that every target exists in the pages' code; the HTTP server; the
  MCP server over stdio (with the official client when the package is installed).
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
