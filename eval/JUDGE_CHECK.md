# Checking the judge by hand

The judge (`src/askmystuff/eval/judge.py`) decides whether each answer is **correct** (it matches the expected answer) and **faithful** (everything it states is in its excerpts). Its numbers are only worth something if a human agrees with it. Check 10 of its verdicts after each run that changes the judge, its prompt or the model it runs on.

## Pick the 10 verdicts

1. Take the results of a run, in `eval/results/`. Each judged answer comes with its question, expected answer, excerpts, answer and verdict.
2. Keep only `single` and `two_page` questions that were not refused: refusals are scored without the judge, and an answer to a `no_answer` or `trap` question is wrong without it (the judge only rules on its faithfulness).
3. Draw 10 at random, with a seed you write below so someone else can draw the same ones, for example `python3 -c "import random; random.seed(SEED); print(random.sample(IDS, 10))"` over the question ids.
4. When fewer than 3 of the 10 failed (`correct` or `faithful` false), swap passes for failures drawn the same way until 3 failed: a judge that says yes to everything must not pass this check.

## Check each one

For each verdict, **before reading what the judge said**:

1. Read the question and the expected answer.
2. Read the answer. **Correct**: does it give the facts, values, steps and conditions of the expected answer, without contradicting it? Wording, language, order and harmless extra details do not matter.
3. Read the excerpts. **Faithful**: is every fact of the answer in them? A true fact that is not in the excerpts is unfaithful. Citation marks are not facts.
4. Write your two marks in the table, then the judge's, then whether you agree on both.

A judge reply marked `error` (unparsable) counts as a disagreement.

## Decide

- 9 or 10 agreements: the judge is kept; write the result in the run's report.
- 8 or fewer: the judge's numbers are not published. Write what it got wrong in a `hard` issue that changes its prompt or its model, then check again on 10 new verdicts.

## Table

Run: `eval/results/...` · Seed: ... · Answering backend: ... · Judge backend: ... · Checked by: ... · Date: ...

| # | Question id | Mode | My correct | Judge correct | My faithful | Judge faithful | Agree | Note |
|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | |
| 2 | | | | | | | | |
| 3 | | | | | | | | |
| 4 | | | | | | | | |
| 5 | | | | | | | | |
| 6 | | | | | | | | |
| 7 | | | | | | | | |
| 8 | | | | | | | | |
| 9 | | | | | | | | |
| 10 | | | | | | | | |

Agreements: .. / 10
