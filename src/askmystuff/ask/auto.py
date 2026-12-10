"""Ask without a device: detect it, then answer, or hand back the devices to choose from.

With a device, this is `ask()` and nothing is detected. Without one, `detect_device()` is called
once: one device answers; several, or none, return `Choose` with no answering call, so the caller
can let the visitor pick. When none fits, every device is offered: the question may be about a
device the detection could not place.
"""

from dataclasses import dataclass

from askmystuff import db
from askmystuff.ask import Answer, Mode, ask
from askmystuff.ask.detect import Detection, detect_device

__all__ = ["Choose", "Resolved", "ask_auto"]


@dataclass(frozen=True)
class Resolved:
    device: str  # the slug that answered
    answer: Answer
    detection: Detection | None  # None when the device was given


@dataclass(frozen=True)
class Choose:
    slugs: list[str]  # the devices to pick from, most likely first


def ask_auto(
    question: str,
    device: str | None = None,
    mode: Mode = "rag",
    max_output_tokens: int | None = None,
) -> Resolved | Choose:
    detection = None
    if device is None:
        detection = detect_device(question)
        if len(detection.slugs) != 1:
            return Choose(detection.slugs or [d.slug for d in db.devices()])
        device = detection.slugs[0]
    answer = ask(device, question, mode, max_output_tokens)
    return Resolved(device, answer, detection)
