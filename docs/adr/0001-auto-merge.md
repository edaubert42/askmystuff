# 1. Agent PRs merge on their own

Date: 2026-12-09. Status: accepted, completed by [ADR 0002](0002-eval-gates-auto-merge.md).

## Context

askmystuff must ship fast; the owner learns the theory afterwards. Waiting for the owner's click on each agent PR is the slowest step of the chain.

## Decision

`.github/workflows/agent-merge.yml` squash-merges an `agent/*` PR, with no model involved, when:

- the required checks `checks`, `size`, `secrets`, `description` and `review` passed on its last commit;
- the reviewer's latest verdict (`claude[bot]`) came after that commit and says `ready to merge`;
- it changes nothing under `.github/`. An agent must never change its own workflows and merge itself, so those PRs wait for the owner.

`main` is protected: these checks are required and nothing is pushed to it directly.
A merge made with `GITHUB_TOKEN` fires no workflow, so the same job closes the PR's issues and starts the coder on what they unblocked. The learner and the push CI on `main` do not run after these merges.

## Consequences

- The owner reads merged PRs after the fact, not before.
- Tests carry the weight: the reviewer checks one test per acceptance criterion that fails when the feature breaks.
