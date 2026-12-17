"""The strip under the home page's field: the whole manual against rag, from the latest results.

`render(results_dir)` gives the strip's HTML, or "" when there is no readable results file or it
lacks a mode: the page then has no strip, and never a number that was not measured. The numbers
are those of `/benchmark`, read by the same `benchmark.latest`.
"""

from pathlib import Path

from askmystuff.api import benchmark

__all__ = ["render"]

LANES = [  # the slower mode's lane first, as in the target
    ("full", "LLM + manuel entier", "le manuel dans le prompt", ""),
    ("rag", "RAG", "5 passages retrouvés", " me"),
]


def lane(mode: str, name: str, note: str, css: str, found: dict[str, benchmark.Values]) -> str:
    latency = found["latency"]
    width = 100 * latency[mode] / (max(latency.values()) or 1)
    return (
        f'<div class="lane{css}"><span class="who">{name}<small>{note}</small></span>'
        f'<span class="track"><i class="bar" style="width:{width:.1f}%"></i></span>'
        f'<span class="num">{benchmark.seconds(latency[mode])}'
        f"<small>{benchmark.dollars(found['cost'][mode])} · "
        f"{benchmark.percent(found['correct'][mode])}</small></span></div>"
    )


def render(results_dir: Path = benchmark.RESULTS_DIR) -> str:
    latest = benchmark.latest(results_dir)
    if latest is None:
        return ""
    _, rows = latest
    found = benchmark.metrics(rows)
    if any(mode not in found[key] for mode, *_ in LANES for key in ("latency", "cost", "correct")):
        return ""
    lanes = "".join(lane(*spec, found) for spec in LANES)
    return (
        '<div class="race" role="group" aria-label="Même question, deux méthodes">'
        f'<div class="race-title">Même question, deux méthodes</div>{lanes}'
        f'<a class="race-note" href="/benchmark">Justesse jugée sur {benchmark.questions(rows)} '
        "de référence · voir le benchmark</a></div>"
    )
