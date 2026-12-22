"""The benchmark's table, a column per mode, and the difference with an earlier run.

A row is what `eval.run` writes for a question and a mode; its `status` is `ok`, `error` or
`context_overflow`. Rates and medians are over the `ok` rows. Correct refusals is the share of the
`no_answer` and `trap` questions refused; recall@5, the share of the `rag` questions with an
expected page that had it among the 5 chunks.
"""

import math
import statistics
from collections.abc import Callable, Sequence
from typing import Any

from askmystuff.eval.judge import UNANSWERABLE

__all__ = ["NOISE", "comment", "difference", "dropped", "summarize", "table", "unmeasured"]

Row = dict[str, Any]
Summary = dict[str, dict[str, float | None]]

NOISE = "With 40 questions, a 1 or 2 point gap is noise."
# (metric, format of its value); a metric with nothing to measure is `-`.
METRICS = [
    ("questions", "d"),
    ("answered", "d"),
    ("context_overflow", "d"),
    ("errors", "d"),
    ("correctness", ".2f"),
    ("faithfulness", ".2f"),
    ("correct refusals", ".2f"),
    ("recall@5", ".2f"),
    ("median latency (s)", ".2f"),
    ("p95 latency (s)", ".2f"),
    ("median cost ($)", ".4f"),
]
DROPS = ("recall@5", "correct refusals")  # lower than in the earlier run fails a comparison
EPSILON = 1e-9  # below it, two floats are the same value


def share(rows: Sequence[Row], test: Callable[[Row], bool]) -> float | None:
    return sum(test(row) for row in rows) / len(rows) if rows else None


def summarize(rows: Sequence[Row]) -> Summary:
    """The metrics of each mode, in the order the modes first appear."""
    summary: Summary = {}
    for mode in dict.fromkeys(row["mode"] for row in rows):
        mine = [row for row in rows if row["mode"] == mode]
        ok = [row for row in mine if row["status"] == "ok"]
        latency = sorted(row["timings"]["total_s"] for row in ok)
        rank = math.ceil(0.95 * len(latency)) - 1  # nearest-rank 95th percentile
        cost = [row["cost_usd"] for row in ok]
        summary[mode] = {
            "questions": len(mine),
            "answered": len(ok),
            "context_overflow": sum(row["status"] == "context_overflow" for row in mine),
            "errors": sum(row["status"] == "error" for row in mine),
            "correctness": share(ok, lambda r: r["verdict"]["correct"]),
            "faithfulness": share(ok, lambda r: r["verdict"]["faithful"]),
            "correct refusals": share([r for r in ok if r["type"] in UNANSWERABLE], _refused),
            "recall@5": share([r for r in ok if r["recall_hit"] is not None], _hit),
            "median latency (s)": statistics.median(latency) if ok else None,
            "p95 latency (s)": latency[rank] if ok else None,
            "median cost ($)": statistics.median(cost) if ok else None,
        }
    return summary


def _refused(row: Row) -> bool:
    return row["refused"]


def _hit(row: Row) -> bool:
    return row["recall_hit"]


def render(modes: list[str], cell: Callable[[str, str, str], str]) -> str:
    """A Markdown table; `cell(mode, metric, format)` writes each cell."""
    lines = ["| metric | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for label, fmt in METRICS:
        lines.append(f"| {label} | " + " | ".join(cell(mode, label, fmt) for mode in modes) + " |")
    return "\n".join(lines) + "\n"


def _show(value: float | None, fmt: str) -> str:
    return "-" if value is None else format(value, fmt)


def _gap(value: float | None, before: float | None, fmt: str) -> str:
    """`value - before`, signed; `-` when either has no value."""
    if value is None or before is None:
        return "-"
    gap = value - before
    return format(0 if abs(gap) < EPSILON else gap, f"+{fmt}")


def table(summary: Summary) -> str:
    return render(list(summary), lambda mode, label, fmt: _show(summary[mode][label], fmt))


def difference(new: Summary, old: Summary) -> str:
    """The table of `new` minus `old`; `-` when either has no value."""

    def cell(mode: str, label: str, fmt: str) -> str:
        return _gap(new[mode][label], old.get(mode, {}).get(label), fmt)

    return render(list(new), cell)


def unmeasured(summary: Summary) -> int:
    """How many questions a failed model call left without a measure, over the modes."""
    return sum(int(metrics["errors"] or 0) for metrics in summary.values())


def comment(new: Summary, old: Summary | None) -> str:
    """A pull request's comment: what failed or dropped, then per mode each metric, its baseline
    (`old`), its value and the difference, then the noise warning. Without a baseline, `-`."""
    if missing := unmeasured(new):
        plural = "s" if missing > 1 else ""
        verdict = f"**{missing} question{plural} not measured: a model call failed.** "
        verdict += "The check fails, run it again."
    elif old is None:
        verdict = "No baseline to compare with."
    elif worse := dropped(new, old):
        verdict = f"**Dropped: {', '.join(worse)}.** The check fails."
    else:
        verdict = "No drop in recall@5 or correct refusals."
    lines = ["## Evaluation", "", verdict]
    for mode in new:
        before = (old or {}).get(mode, {})
        lines += [
            "",
            f"### {mode}",
            "",
            "| metric | baseline | this run | difference |",
            "|---|---|---|---|",
        ]
        for label, fmt in METRICS:
            value, base = new[mode][label], before.get(label)
            lines.append(
                f"| {label} | {_show(base, fmt)} | {_show(value, fmt)} | {_gap(value, base, fmt)} |"
            )
    return "\n".join([*lines, "", NOISE]) + "\n"


def dropped(new: Summary, old: Summary) -> list[str]:
    """The `mode metric` pairs of recall@5 and correct refusals that fell below the earlier run.

    A metric measured then and not any more (every question failed) fell as far as it can.
    """
    return [
        f"{mode} {label}"
        for mode in new
        for label in DROPS
        if _fell(new[mode][label], old.get(mode, {}).get(label))
    ]


def _fell(now: float | None, before: float | None) -> bool:
    if before is None:
        return False
    return now is None or now < before - EPSILON
