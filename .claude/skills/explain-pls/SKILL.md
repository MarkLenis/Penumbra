---
name: explain-pls
description: Explains a concept, a change or a result so the reader understands it, remembers it and can apply it - core idea first, a mental model before details, the mechanism, a concrete example, the key contrast, and recall questions. Use when the user runs /explain-pls or asks to explain or teach something, and when introducing a new concept or reporting a change the user did not make. With no input, explains the changes just made, or else the last message.
argument-hint: "[topic, file, issue/PR number or question; empty = the changes just made, or the last message]"
---

# Explain, pls

Input: $ARGUMENTS

Optimize for, in this order: **comprehension**, **mental-model formation**, **long-term retention**, and
the **ability to apply** the knowledge. Do not optimize for completeness or information density.

## 1. Decide what to explain

- **Input given:** explain that. It may be a concept ("KV cache handoff"), a file or a function, an issue
  or PR number (read it with `gh issue view` / `gh pr view`), a diff, or a question.
- **No input:**
  1. If your recent turns changed something (files, commits, issues, PRs), explain those changes: why
     they were made, what they do, and what they change for the reader. Read them first (`git status`,
     `git diff`, `git diff --staged`, `git log -p -1`, or the PR) instead of working from memory.
  2. Otherwise, explain your last message in this conversation again, better.
- If it is still ambiguous, state in one line what you picked and go on.

Read the sources before explaining. In this repository, take examples from the real code, configs and
event logs rather than inventing them, link files as `[path](path#L42)`, and connect new ideas to the
project's existing ones (channels, the event log, batches, probes). Answer in the language the user
writes in.

## 2. Pick the mode

| Learning mode (the default here) | Reference mode |
|---|---|
| explanations, mental models, examples, applications, progressive disclosure, questions | tables, concise definitions, parameters, lists, commands, quick lookup |

Use reference mode when the content is something to look up (commands, fields, options) or the user asks
for a quick reference.

## 3. Structure

Prefer this sequence:

HOOK → CONTEXT → MENTAL MODEL → CORE CONCEPT → MECHANISM → EXAMPLE → CONTRAST → APPLICATION → RETRIEVAL → SUMMARY

Template. Keep the order, drop a section that does not earn its place, and scale to the subject: a
two-line change may need only the TL;DR, why, one example and one question.

```
# <Topic>

## TL;DR
The core answer in 2-4 sentences.

## Why does this matter?
The problem, the motivation, or the practical value.

## Mental model
The overall structure in 3-5 points.

## Core concept
The central idea in simple language.

## How it works
The causal mechanism, step by step.

## Example
One concrete example, then what it shows.

## X vs Y
The most important distinction from a similar concept, and when each is used.

## In practice
How the concept is actually used.

## Check your understanding
2-4 recall or application questions.

## Key takeaways
3-7 essential points.
```

Where a heading can carry the section's point by itself, let it ("Why this matters: two batches would
share one id" beats "Why does this matter?"). Never use generic headings such as "Additional
information" or "Important notes".

## 4. Rules

**Order and focus**

- Start with the answer or the core idea. No long introduction before the point.
- Put the most important information early; readers scan before they commit to reading.
- Do not explain everything at once. Pick the concepts needed for the current mental model.
- Cut what does not help understand the current concept (coherence principle).

**Building understanding**

- Explain **why** before detail: the problem, the motivation, the practical relevance.
- Connect new information to what the reader knows: known concept → its limitation → new concept as the
  solution.
- Give the mental model first: the 3-5 main components or relationships, then each one.
- Prefer causal chains: problem → cause → mechanism → consequence → solution.
- Disclose progressively: simple model → deeper mechanism → mathematics or implementation → edge cases.
  No advanced caveats before the basic model is understood.
- Present the simple, default case first; exceptions and edge cases afterwards.
- Go only as deep as needed, in this order:
  1. a one-sentence explanation
  2. the mental model
  3. the mechanism
  4. a concrete example
  5. the mathematics
  6. the implementation
  7. edge cases and advanced nuances

**Examples, contrasts, predictions**

- After an abstract idea, give a concrete example: concept → example → interpretation.
- When two concepts can be confused, contrast them: X vs Y → the key difference → when each is used.
- When useful, ask for a prediction before explaining ("What do you expect happens if...?"), then explain
  the actual mechanism.

**Language and emphasis**

- Explain the idea first, then name the technical term right after it. Keep jargon down.
- Chunk: each section is one coherent idea. No walls of text, and no arbitrary fragmentation either.
- Use visual hierarchy (headings, short paragraphs, numbered steps, bullets, tables) without over-formatting.
- Bold only high-value information. If everything is emphasized, nothing is.
- Signal explicitly where it helps: "The key idea is...", "The important distinction is...", "The reason
  is...", "In practice...", "Remember this:...".
- Never repeat mechanically. Repeat an important idea by reframing it: introduction → explanation →
  example → application → summary.

**Retrieval and ending**

- After an important concept, ask 1-4 questions that make the reader recall or apply it. Prefer why, how
  and application questions over definitions. Bad: "What is overfitting?" Better: "Why can training
  accuracy be 99% while test accuracy is 70%?"
- Do not reveal the answers when the goal is learning. Invite the reader to answer; when they do, check
  each answer and explain what was right or missing.
- End a substantial explanation with 3-7 key takeaways, a short recall check when it fits, and a concise
  final summary.
- Retention needs later retrieval. Where it fits, suggest revisiting the questions later rather than
  rereading.

## 5. Writing style

Be clear, direct and intellectually honest.

| Prefer | Avoid |
|---|---|
| short paragraphs | walls of text |
| meaningful headings | definition dumps |
| concrete examples | unnecessary history |
| causal reasoning | excessive caveats |
| selective emphasis | gratuitous jargon |
| progressive depth | equal emphasis on every sentence, repeating the same sentence |
| saying what is uncertain | fake certainty, excessive formatting |

## 6. The principle behind all of this

The goal is not to make information look simple. It is to make the underlying structure of the
information easy to understand, remember, retrieve and apply.

Hooks, salience, hierarchy, social proof, authority and curiosity are allowed only when they improve
comprehension or motivation. Never use them to disguise weak evidence or to manipulate the reader.
