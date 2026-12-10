"""Find the devices a question is about, when it is asked without one.

One `llm.complete()` call gets every device of `db.devices()` and the question, with the prompt of
`ask/detect_prompt.py`, and returns the slugs the question may concern, most likely first. An LLM
rather than keywords: "le voyant d'encre clignote" names no device, yet only the printer fits.
A device added to the database is in the next prompt, with no code change.
"""

import time
from dataclasses import dataclass

from askmystuff import db, llm
from askmystuff.ask import detect_prompt
from askmystuff.ask.detect_prompt import Candidate
from askmystuff.llm import Completion

__all__ = ["Detection", "detect_device"]


@dataclass(frozen=True)
class Detection:
    slugs: list[str]  # known slugs only, in the model's order; [] when none fits
    completion: Completion  # tokens and cost, for the trace
    seconds: float  # duration of the model call


def detect_device(question: str) -> Detection:
    devices = db.devices()
    candidates = [Candidate(d.slug, d.label, d.brand, d.model) for d in devices]
    user = detect_prompt.user_prompt(candidates, question)
    start = time.perf_counter()
    completion = llm.complete(detect_prompt.SYSTEM, user)
    seconds = time.perf_counter() - start
    slugs = detect_prompt.slugs(completion.text, [d.slug for d in devices])
    return Detection(slugs, completion, seconds)
