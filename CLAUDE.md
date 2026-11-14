# CLAUDE.md

The project context holds the overview, the layout, the commands, the workflow and the rules of this
repository. It is loaded here so that every session starts with it:

@docs/project_context.md

**Follow the rules stated in the project context in every task.** They apply to Claude as they apply to
the team. When this file and the project context disagree, the project context wins; fix the
disagreement (rule 3).

## How Claude applies the rules

1. **New problems go into issues.** A problem you find that is outside the current task is filed with
   `gh issue create`, following rule 1 (search first, the form's headings, a label). Do not fix it inside
   an unrelated PR. Give the issue number in your reply.
2. **Ready issues get the Ready status.** After a PR closes an issue, or when asked what to work on next,
   check which issues became ready (rule 2) and set them to Ready on the board. If `gh` lacks the
   `project` scope, list the issues that should move and ask the user to run `gh auth refresh -s project`
   or move them by hand.
3. **A change updates the docs that describe it.** Before you finish a task that changed files, go
   through the table in rule 3 and update every markdown file it names for that change, including the
   project context and this file, in the same branch. Say which docs you updated.
4. **Explain with /explain-pls.** When you introduce a new concept or report a change the user did not
   make, explain it following `.claude/skills/explain-pls/SKILL.md`. Short factual answers, PR bodies
   and issue bodies stay concise (reference mode).

## Working in this checkout

- Never commit to `main`: branch, then open a PR as the Workflow section describes.
- Pass `--log` to a scratch path when you run the table or the batch runner only to try something, so the
  tracked logs in `data/` do not grow. To try a batch config, add `--games N` (N games per run; needs `--log`).
- There is no GPU in CI or in the GitHub `@claude` runs; check changes with `--mock` and the tests. The `gpu`
  tests (`python -m pytest -m gpu`) do not run in CI: say in the PR that they were not run.
