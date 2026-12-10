"""No agent can start a subagent: a run that ends while one still works loses its work."""

import shlex
from pathlib import Path

import pytest
import yaml

WORKFLOWS = sorted((Path(__file__).parents[1] / ".github/workflows").glob("agent-*.yml"))


def _claude_steps():
    for path in WORKFLOWS:
        for name, job in yaml.safe_load(path.read_text())["jobs"].items():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("anthropics/claude-code-action@"):
                    yield pytest.param(step["with"]["claude_args"], id=f"{path.stem}:{name}")


@pytest.mark.parametrize("claude_args", list(_claude_steps()))
def test_no_agent_can_start_a_subagent(claude_args: str):
    words = shlex.split(claude_args)
    assert "--disallowedTools" in words
    denied = words[words.index("--disallowedTools") + 1].split(",")
    assert {"Agent", "Task"} <= set(denied)
