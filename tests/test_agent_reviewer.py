"""The reviewer reviews again after a push by an agent or by the owner, never by anyone else."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).parents[1] / ".github/workflows/agent-reviewer.yml"


def test_a_push_by_the_owner_or_an_agent_starts_a_new_review():
    condition = " ".join(yaml.safe_load(WORKFLOW.read_text())["jobs"]["review"]["if"].split())
    assert "github.event.sender.login == 'claude[bot]'" in condition
    assert "github.event.sender.login == github.repository_owner" in condition
