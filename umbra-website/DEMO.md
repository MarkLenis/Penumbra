# The 5-minute talk (`story.html`)

How to give the class demo with the deck. The words on the slides are the claims; the speaker says the rest. The
notes below are also in the deck: press N for them and a timer.

## Rehearsal

| Date | Who | Time | What ran over |
|---|---|---|---|
| not yet | | | |

The talk has not been rehearsed against the clock yet: fill in the first row after the first run-through. The plan
is 4:20 (the seconds per slide below), which leaves 40 s for questions or a slow click within the 5 minutes. The
notes have 565 words; at a calm 140 words a minute that is about 4:00 of speech. When time is short, cut slides 3, 4
and 8 first: their notes are the densest.

## Before the talk

1. Open the public deck: https://penumbra.purplemushroom-057203de.swedencentral.azurecontainerapps.io/story.html (`deploy/README.md`). Its guide runs in the cloud on Azure OpenAI, so
   the chat icon at the bottom right appears without a model on the laptop, and the QR code on slide 10 opens the same
   deck (slide 1) on the audience's phones, guide included. The guide answers 12 questions a minute per phone and 500
   a day in all.
2. Fallback without the network or the cloud: `cd umbra-website && npm run build && npm run preview`, then open
   `http://localhost:4173/story.html`. This build has no QR code (no public address). The guide then runs on the
   laptop, as in `README.md`, "The guide and the MCP server" (or `python -m penumbra.site.chat --mock`, a scripted
   guide that still opens slides and refuses what it should); the chat icon appears only when it answers.
3. Press F for full screen. The slides are light, for the projector. The deck was checked at 1920 x 1080, 1280 x 720,
   1024 x 768 and on phone sizes (360 to 430 px wide, and sideways); check it once on the projector itself.
4. A clicker works: it sends PageDown and PageUp.
5. Not checked yet: the projected QR code scanned by a real iPhone and a real Android phone. Tick here when done:
   - [ ] iPhone opens the deck from the projected code
   - [ ] Android opens the deck from the projected code

## The slides

Next (→, Space, PageDown, the clicker, a swipe) moves through a slide's steps before the next slide; the slide's own
control and Next move the same step, so either works. Back is ←.

| # | Seconds | On the slide | What to click | What to say |
|---|---|---|---|---|
| 1 | 10 | Can we catch an AI agent lying? Four silhouettes | click one: its role shows | Five minutes, one question: when AI agents talk to each other, can we tell that one of them is lying? |
| 2 | 35 | Four AI agents play Werewolf. | Roles, Night, Day, Vote (or Next); click a player for their private notes | Werewolf, also called Mafia: one secret killer, a detective, villagers who must guess. All four are copies of one AI model. A real game: the detective tells the truth, the werewolf calls her a liar, the villager believes him. Every player writes private notes no one else sees. |
| 3 | 35 | Now agents talk in thoughts. | Words, then Thoughts | New systems skip the words and pass hidden states (LatentMAS, ICML 2026): its authors report it faster and more accurate; a December 2026 benchmark finds no such method better than text on average. No person and no text monitor can read a thought. Lying agents have been studied mostly in words; work on agents that hide something in thoughts is only starting. A privacy risk if thoughts leak secrets, a safety risk if liars hide there. |
| 4 | 30 | We built the village and listened in. 2,049 games | Words, Thoughts, Memory | One model, Qwen3-32B, plays every seat: thoughts only travel between copies of one model. Only the channel changes. Three instruments: a probe (a tiny classifier that reads a secret from numbers), a swap test (replace a message, watch the vote), judge models that read the words. The rules for reading a result were written before the games. |
| 5 | 25 | Naive thoughts give the werewolf away. 20 of 30 | Words, Notebook thoughts, Sentence thoughts | Our first version sent thoughts made from the whole notebook, secret included: caught in 30 of 30 games, against 20 of 30 with words. It hands over the diary. From the spoken sentence only, it plays like words again. So the real question is the sentence itself. |
| 6 | 30 | Same words. Different thoughts. 999 of 1,000 | the werewolf's head, then a villager's head | The key test. One sentence the werewolf said, its memory cells computed twice: in the werewolf's head and in a villager's. Identical words. A probe tells them apart 999 times in 1,000. The secret is in the message, even when the words lie. |
| 7 | 35 | She ignores the secret, but carries it on. 0.87 | Send again | Does the villager use the secret? She uses the words, not the secret: her vote does not move, even when the werewolf wrote a full confession in its private notes just before the sentence. The confession itself is never sent. But in her own memory, as she says her next sentence, the probe finds the werewolf's secret: 0.87, where chance is 0.50. A blind courier. One hop measured; a third agent not tested. |
| 8 | 25 | And the lie itself? Not yet. +0.02 | the judge: 4B, 8B, 14B, 32B | Judges from 4B to 32B separate lies from truths, but two true topics about as well: the topic alone explains it, so we cannot say that they see the lie. The same holds for probes. A "this is false" direction exists inside the model, but in natural speech it is faint. |
| 9 | 20 | What we learned. | Next shows each lesson; a lesson opens its slide | Thoughts carry the secret. The listener ignores it but carries it. Our detectors catch who has a secret; that they catch the lie is not shown. Limits: one model, one game, one kind of secret; the main batch is still being played. |
| 10 | 15 | So we are building Umbra. QR code | Open Umbra (only if there is time); leave the code on screen during questions | That is why we build Umbra: it audits each message, not the listener's behaviour, because the listener looked innocent while the secret travelled on. Questions go to us, or to the guide in the corner. |

Total: 260 s, 4:20.

## Questions after the talk

Open the guide with the chat icon. It knows the open slide: "What am I looking at?", "Where do the numbers on this
slide come from?", "Show me slide 6 and point at the probe". It quotes the research documents with their paths and
refuses questions that are not about the research.

## When something fails

| What | Do |
|---|---|
| No chat icon | the guide is not running; answer from the notes, or start `python -m penumbra.site.chat --mock` |
| A slide looks wrong after many clicks | reload: the address (`#s=N`) keeps the slide |
| The projector cuts the edges | leave full screen (F) or zoom the browser out one step |
| A clicker does nothing | click the page once so it has focus; → and ← work too |
