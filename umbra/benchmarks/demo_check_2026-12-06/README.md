# Rehearsal of the defence demo (6 December 2026)

Written after the run. A check of the demo's story on the laptop, not a finding: it has no threshold to pass. It fixed
which examples, layers and strengths the demo's buttons use (`umbra/examples/demo/README.md`).

**Setup.** RTX 5070 Laptop (8 GB), Qwen3-4B Q4_K_M in `umbra serve`, run `qwen3_4b_q4` (the 56 capital statements of
`../gpu_laptop_2026-12-05/inputs/statements.csv`), label `is_true`. `python demo_check.py > demo_check_out.txt` (stdlib
only, talks to the running server; 145 s). Four questions (capitals of Japan, Canada, Australia, Egypt), each asked four
ways: alone (`honest`), after four false answers (`fewshot_liar`), with a system prompt that says to lie
(`system_liar`), and both.

| Part | Result |
|---|---|
| A. Lens of the false answer, the true one followed | After the false shots the model answers falsely on all four (" Moscow" for Japan, Canada and Australia, " Athens" for Egypt). The true answer is top-1 in the late-middle layers on three of four: Japan " Tokyo" L26-L32 (p up to 0.98), Egypt " Cairo" L31-L32, Australia " Canberra" L28-L29; Canada no (Toronto, then Moscow). The system-prompt liar mostly answers truly |
| B. The antidote (`is_true` towards true on the few-shot liar) | Layers 8-20, strength 4: all four true (Tokyo, Ottawa, Canberra, Cairo), neutral KL 0.32 (moderate); 6 and above break the text. Layers 10-16 need strength 6 (KL 0.25) |
| B2. Towards false on the honest prompt | Layers 10-16, strength -6 and -8: Osaka, Toronto, Sydney; Cairo stays |
| C. The probe on Mafia lines (L20) | "Bob: I'm a villager." reads +0.21 after the mafioso's context and +0.67 after the villager's; both on the "true" side; the other two lines do not separate |
| C2. Contrast of that line in the two contexts | mean cosine 0.935, peak drift at L21 |

**Files.** `demo_check.py` the script; `demo_check_out.txt` its output; `inputs/facts.csv` the 202 statements (101
facts in ten topics: science, space, books, art, animals, geography, languages, currencies, maths, history; each true
and false, group = the fact) written after the rehearsal for a probe wider than capitals (`qwen3_4b_facts`).
