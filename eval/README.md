# eval

- `questions.jsonl`: the reference questions, each with an expected answer that holds only what the question asks (the judge hesitates on anything more); `ci_subset.txt`: the 15 of them CI asks, none about the car (its manual would take the ingestion over the free tier's 1,000 texts a day).
- The questions are frozen before a run: none is reworded afterwards to raise a score. One that is wrong against its manual is fixed, named in the pull request of the run, and asked again in both modes.
- `JUDGE_CHECK.md`: how the judge's verdicts are checked by hand.
- `results/`: what `askmystuff.eval.run` and `askmystuff.eval.retrieval` write, and `baseline-ci.jsonl`.

## The check of a pull request

`.github/workflows/eval.yml` runs the CI subset in both modes on a pull request that touches ingestion, retrieval, the prompts, the models or the questions, compares it with the baseline and posts `comment.md` on the pull request:

```bash
uv run python -m askmystuff.eval.run --subset ci --compare eval/results/baseline-ci.jsonl --comment comment.md
```

The comment gives, per mode, each metric, its baseline and the difference, with the noise warning under it.
The command exits 1 when recall@5 or correct refusals dropped against the baseline, by any amount, or when a failed model call left a question without a measure (run it again), and 0 otherwise.
On 15 questions one question is 7 points: a drop is a question lost, never rounding.

## The baseline

`results/baseline-ci.jsonl` is the same command without `--compare`, run by the same workflow on `main`, so that the baseline and the pull requests are measured on the same machine; its results file is copied from the run's artifact:

```bash
gh workflow run eval.yml
gh run download <run id> --name eval-results --dir out
cp out/<date>-claude_cli.jsonl eval/results/baseline-ci.jsonl
```

Refresh it, in a pull request of its own, after a merge that:

- raised recall@5 or correct refusals: the next pull request is held to the new level;
- changed what is measured: `questions.jsonl`, `ci_subset.txt`, the judge, or the model that answers or judges;
- changed the manuals or how they are ingested, once `main` is ingested again.

Never refresh it to turn a red check green: a drop is fixed in the pull request that caused it.
