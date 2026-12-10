"""What every backend returns, and the errors they raise."""

import re
from dataclasses import dataclass

# What Gemini ("exceeds the maximum number of tokens") and the Claude CLI ("Prompt is too long")
# say of a prompt that does not fit the model's context.
OVERFLOW = re.compile(r"exceeds the maximum number of tokens|prompt is too long", re.IGNORECASE)


class LLMError(Exception):
    """A model call failed: bad configuration, a failed subprocess or an HTTP error."""


class ContextOverflow(LLMError):
    """The prompt is longer than the model's context: a whole manual in `full` mode, say."""


def failure(message: str) -> LLMError:
    """The error of a failed call: a `ContextOverflow` when it says the prompt is too long."""
    return ContextOverflow(message) if OVERFLOW.search(message) else LLMError(message)


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    model: str
