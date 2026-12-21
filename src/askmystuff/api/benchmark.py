"""The benchmark page: the latest results of `eval.run`, as bar charts drawn in SVG.

`render(results_dir)` reads the last `*.jsonl` whose name starts with a run's date, so never CI's
`baseline-ci.jsonl`; no file, or one that is not a results file, gives a page that says so. The
numbers are those of `eval.report`, worked out again: `api` and `eval` do not import each other.
Charts are inline SVG, coloured by the classes of `page.css`.
"""

import json
import statistics
from collections.abc import Callable, Sequence
from html import escape
from pathlib import Path
from typing import Any

__all__ = ["RESULTS_DIR", "render"]

RESULTS_DIR = Path(__file__).parents[3] / "eval" / "results"
UNANSWERABLE = ("no_answer", "trap")  # the question types whose right answer is a refusal
NOISE = "Avec 40 questions, un écart de 1 ou 2 points est du bruit."
EMPTY = "Aucun résultat lisible dans <code>eval/results</code> : lancez <code>eval.run</code>."

Row = dict[str, Any]
Values = dict[str, float]  # a metric of each mode that has one

BAR_X, BAR_MAX, WIDTH = 60, 440, 560  # the SVG's units: names, then the longest bar, then room
ROW_H, BAR_H = 34, 26
PAGE = Path(__file__).with_name("static") / "benchmark.html"


def percent(value: float) -> str:
    return f"{value * 100:.0f} %"


def seconds(value: float) -> str:
    return f"{value:.1f} s".replace(".", ",")


def dollars(value: float) -> str:
    return f"${value:.4f}".replace(".", ",")


def _share(rows: Sequence[Row], test: Callable[[Row], bool]) -> float | None:
    return sum(test(r) for r in rows) / len(rows) if rows else None


def metrics(rows: Sequence[Row]) -> dict[str, Values]:
    """Per metric, the value of each mode that has one; rates and medians are over `ok` rows."""
    out: dict[str, Values] = {k: {} for k in ("correct", "refusals", "latency", "cost", "recall")}
    for mode in dict.fromkeys(r["mode"] for r in rows):
        ok = [r for r in rows if r["mode"] == mode and r["status"] == "ok"]
        unanswerable = [r for r in ok if r["type"] in UNANSWERABLE]
        retrieved = [r for r in ok if r["recall_hit"] is not None]
        found: dict[str, float | None] = {
            "correct": _share(ok, lambda r: r["verdict"]["correct"]),
            "refusals": _share(unanswerable, lambda r: r["refused"]),
            "recall": _share(retrieved, lambda r: r["recall_hit"]),
            "latency": statistics.median(r["timings"]["total_s"] for r in ok) if ok else None,
            "cost": statistics.median(r["cost_usd"] for r in ok) if ok else None,
        }
        for key, value in found.items():
            if value is not None:
                out[key][mode] = value
    return out


def chart(title: str, values: Values, show: Callable[[float], str], top: float) -> str:
    parts: list[str] = []
    summary = ", ".join(f"{mode} {show(v)}" for mode, v in values.items())
    for i, (mode, value) in enumerate(values.items()):
        y = 4 + i * ROW_H
        width = round(BAR_MAX * value / top, 1) if top > 0 else 0
        parts.append(
            f'<text class="name" x="0" y="{y + 18}">{escape(mode)}</text>'
            f'<rect class="bar {escape(mode)}" x="{BAR_X}" y="{y}" width="{width}" '
            f'height="{BAR_H}" rx="5"/>'
            f'<text class="value" x="{BAR_X + 8}" y="{y + 18}">{show(value)}</text>'
        )
    label = escape(f"{title} : {summary}")
    return (
        f'<svg class="chart" viewBox="0 0 {WIDTH} {len(values) * ROW_H + 4}" role="img" '
        f'aria-label="{label}">{"".join(parts)}</svg>'
    )


CHARTS: list[tuple[str, str, str, Callable[[float], str], float | None]] = [
    ("Justesse", "plus haut, mieux", "correct", percent, 1.0),
    ("Refus corrects", "plus haut, mieux", "refusals", percent, 1.0),
    ("Latence médiane", "plus bas, mieux", "latency", seconds, None),
    ("Coût médian", "plus bas, mieux", "cost", dollars, None),
    ("Rappel@5", "recherche de rag seulement", "recall", percent, 1.0),
]


def charts(found: dict[str, Values]) -> str:
    cards: list[str] = []
    for title, hint, key, show, scale in CHARTS:
        values = found[key]
        if values:
            top = scale or max(values.values())
            cards.append(
                f'<section class="card"><h2 class="label">{title} <small>{hint}</small></h2>'
                f"{chart(title, values, show, top)}</section>"
            )
    return "".join(cards)


def read_results(path: Path) -> list[Row]:
    """The rows of a results file; ValueError when it is not one."""
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if not rows:
            raise ValueError("no row")
        metrics(rows)  # a row that lacks what the charts need fails here
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise ValueError(f"{path}: not a results file ({error!r})") from error
    return rows


def latest(results_dir: Path) -> tuple[Path, list[Row]] | None:
    """The last results file and its rows: the one reader of the results, for every page.

    None when there is no file or the last one is not a results file.
    """
    try:  # a missing folder globs to nothing
        path = sorted(results_dir.glob("[0-9]*.jsonl"))[-1]
        return path, read_results(path)
    except (IndexError, ValueError):
        return None


def questions(rows: Sequence[Row]) -> str:
    """How many questions a run asked, worded: "5 questions"."""
    count = len({r.get("id") for r in rows})
    return f"{count} question{'s' if count > 1 else ''}"


def facts(rows: Sequence[Row], path: Path) -> str:
    """What the numbers rest on: the questions, the model, the date (the file's name), the noise."""
    models = sorted({str(r["model"]) for r in rows if r["status"] == "ok" and r.get("model")})
    return (
        f'<div class="facts"><p>{questions(rows)}'
        f" · modèle : {escape(', '.join(models) or '-')} · lancé le {escape(path.name[:10])}</p>"
        f"<p>{NOISE}</p></div>"
    )


def body(results_dir: Path) -> str:
    found = latest(results_dir)
    if found is None:
        return f'<section class="card empty"><p>{EMPTY}</p></section>'
    path, rows = found
    return f'<div class="charts">{charts(metrics(rows))}</div>{facts(rows, path)}'


def render(results_dir: Path = RESULTS_DIR) -> str:
    return PAGE.read_text(encoding="utf-8").replace("<!--results-->", body(results_dir))
