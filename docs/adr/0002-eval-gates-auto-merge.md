# 2. A red evaluation holds an agent PR

Date: 2026-12-22. Status: accepted. Completes ADR 0001.

## Context

`.github/workflows/eval.yml` fails when recall@5 or correct refusals drop. It runs only on a PR that can change the answers, so it cannot be a required check of `main`: the other PRs would wait for it forever.

## Decision

`tools/merge_ready.py` also waits for a green `eval` check when the PR touches a path that starts the evaluation, and `agent-merge.yml` wakes up when it ends. The changed files decide, not the presence of the check: a queued evaluation has none yet.

## Consequences

- An agent PR with a red evaluation stays open. The fixer repairs CI, not the evaluation: the owner decides, or asks `@claude`.
- On the owner's PRs a red evaluation warns and does not block.
