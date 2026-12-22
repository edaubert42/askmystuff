"""An agent PR merges on its own once CI and the reviewer agree, then closes its issues.

GitHub is faked through `gh` (the network); the workflow is read at the path GitHub runs.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from merge_ready import EVALUATED, main

WORKFLOW = Path(__file__).parents[1] / ".github/workflows/agent-merge.yml"
FIXER = Path(__file__).parents[1] / ".github/workflows/agent-fixer.yml"
BRANCH = "agent/issue-4-ingest"
DELETE_BRANCH = ["gh", "api", "-X", "DELETE", f"repos/{{owner}}/{{repo}}/git/refs/heads/{BRANCH}"]
Cap = pytest.CaptureFixture[str]
GREEN = ["checks", "size", "secrets", "description", "review"]


def _pr(**change: Any) -> dict[str, Any]:
    pr: dict[str, Any] = {
        "number": 21,
        "state": "OPEN",
        "isDraft": False,
        "headRefName": BRANCH,
        "headRefOid": "abc123",
        "mergeable": "MERGEABLE",
        "body": "Closes #4\n\n## What\n\nIngest.",
        "files": [{"path": "src/askmystuff/ingest.py"}],
        "commits": [{"committedDate": "2026-12-09T10:00:00Z"}],
        "statusCheckRollup": [
            {"name": n, "status": "COMPLETED", "conclusion": "SUCCESS"} for n in GREEN
        ],
    }
    return pr | change


def _verdict(text: str, at: str = "2026-12-09T10:05:00Z", login: str = "claude[bot]"):
    return {"user": {"login": login}, "created_at": at, "body": f"Verdict: {text}\n- line"}


class FakeGh:
    def __init__(self, pr: dict[str, Any], comments: list[dict[str, Any]], refuse: str = ""):
        self.pr, self.comments, self.calls = pr, comments, list[list[str]]()
        self.refuse = refuse  # what GitHub answers when it refuses the merge
        self.keep_branch = ""  # what GitHub answers when it refuses to delete the branch

    def __call__(self, cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        if cmd[1:3] == ["pr", "list"]:
            out = json.dumps([{"number": self.pr["number"]}] if self.pr else [])
        elif cmd[1:3] == ["pr", "view"]:
            out = json.dumps(self.pr)
        elif cmd == DELETE_BRANCH:
            return subprocess.CompletedProcess(cmd, bool(self.keep_branch), "", self.keep_branch)
        elif cmd[1] == "api":
            out = "\n".join(json.dumps(c) for c in self.comments)
        elif cmd[1:3] == ["pr", "merge"] and self.refuse:
            return subprocess.CompletedProcess(cmd, 1, "", self.refuse)
        else:
            out = ""
        return subprocess.CompletedProcess(cmd, 0, out, "")

    def merged(self) -> bool:
        return any(c[1:3] == ["pr", "merge"] for c in self.calls)


def _run(gh: FakeGh, capsys: pytest.CaptureFixture[str], code: int = 0) -> tuple[str, str]:
    assert main([BRANCH], run=gh) == code
    out = capsys.readouterr()
    return out.out, out.err


def test_green_checks_and_ready_verdict_merge_and_close_the_issue(capsys: Cap):
    gh = FakeGh(
        _pr(), [_verdict("changes needed", "2026-12-09T09:00:00Z"), _verdict("ready to merge")]
    )
    out, _ = _run(gh, capsys)
    merge = next(c for c in gh.calls if c[1:3] == ["pr", "merge"])
    assert "--squash" in merge and "abc123" in merge  # only the commit that was checked
    assert ["gh", "issue", "close", "4", "--reason", "completed"] in gh.calls
    assert out.split() == ["4"]


@pytest.mark.parametrize(
    ("pr", "comments", "why"),
    [
        (
            _pr(files=[{"path": ".github/workflows/ci.yml"}]),
            [_verdict("ready to merge")],
            ".github/",
        ),
        (_pr(headRefName="docs/ui"), [_verdict("ready to merge")], "agent branch"),
        (_pr(isDraft=True), [_verdict("ready to merge")], "open"),
        (_pr(), [_verdict("changes needed")], "changes"),
        (_pr(), [_verdict("ready to merge", "2026-12-09T09:59:00Z")], "last commit"),
        (_pr(), [_verdict("ready to merge", login="claude")], "last commit"),  # not the bot
        (_pr(), [], "last commit"),
    ],
)
def test_no_merge_without_agreement_or_when_workflows_change(
    pr: dict[str, Any], comments: list[dict[str, Any]], why: str, capsys: Cap
):
    gh = FakeGh(pr, comments)
    out, err = _run(gh, capsys)
    assert not gh.merged() and out == ""
    assert why in err


@pytest.mark.parametrize(
    "rollup",
    [
        [{"name": n, "status": "COMPLETED", "conclusion": "SUCCESS"} for n in GREEN[:-1]],
        [{"name": n, "status": "COMPLETED", "conclusion": "SUCCESS"} for n in GREEN[1:]]
        + [{"name": "checks", "status": "COMPLETED", "conclusion": "FAILURE"}],
        [{"name": n, "status": "COMPLETED", "conclusion": "SUCCESS"} for n in GREEN[1:]]
        + [{"name": "checks", "status": "IN_PROGRESS", "conclusion": None}],
    ],
    ids=["review-missing", "ci-red", "ci-running"],
)
def test_no_merge_until_every_required_check_is_green(rollup: list[dict[str, Any]], capsys: Cap):
    gh = FakeGh(_pr(statusCheckRollup=rollup), [_verdict("ready to merge")])
    _, err = _run(gh, capsys)
    assert not gh.merged()
    assert "checks" in err or "review" in err


def test_a_queued_job_outside_the_required_checks_does_not_hold_the_merge(capsys: Cap):
    rollup = _pr()["statusCheckRollup"] + [
        {"name": "on-mention", "status": "QUEUED", "conclusion": None}
    ]
    gh = FakeGh(_pr(statusCheckRollup=rollup), [_verdict("ready to merge")])
    _run(gh, capsys)
    assert gh.merged()


@pytest.mark.parametrize(
    ("evaluation", "merges"),
    [
        ([{"name": "eval", "status": "COMPLETED", "conclusion": "FAILURE"}], False),
        ([{"name": "eval", "status": "IN_PROGRESS", "conclusion": None}], False),
        ([], False),  # queued behind the run of an earlier push, it has no check yet
        ([{"name": "eval", "status": "COMPLETED", "conclusion": "SUCCESS"}], True),
    ],
    ids=["red", "running", "queued", "green"],
)
def test_a_pr_that_can_change_the_answers_waits_for_a_green_evaluation(
    evaluation: list[dict[str, Any]], merges: bool, capsys: Cap
):
    files = [{"path": "README.md"}, {"path": "src/askmystuff/retrieval/search.py"}]
    rollup = _pr()["statusCheckRollup"] + evaluation
    gh = FakeGh(_pr(files=files, statusCheckRollup=rollup), [_verdict("ready to merge")])
    _, err = _run(gh, capsys)
    assert gh.merged() is merges
    assert merges or "eval" in err


def test_the_merge_waits_for_the_evaluation_on_the_very_paths_that_start_it():
    evaluation = yaml.safe_load(WORKFLOW.with_name("eval.yml").read_text())
    assert set(EVALUATED) == set(evaluation[True]["pull_request"]["paths"])


def test_no_open_pr_does_nothing(capsys: Cap):
    gh = FakeGh({}, [])
    assert _run(gh, capsys)[0] == ""
    assert not gh.merged()


def test_workflow_runs_after_ci_and_review_and_starts_the_unblocked_issues():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    runs = workflow[True]["workflow_run"]  # PyYAML reads the key `on` as True
    assert {"CI", "Agent reviewer", "PR description", "Eval"} <= set(runs["workflows"])
    script = WORKFLOW.read_text()
    assert "tools/merge_ready.py" in script and "tools/blockers.py unblocked" in script
    assert "persist-credentials: false" in script
    assert "ref:" not in script  # main's code, never the PR's


def test_a_pr_in_conflict_with_main_is_handed_to_the_fixer_not_merged(capsys: Cap):
    gh = FakeGh(_pr(mergeable="CONFLICTING"), [_verdict("ready to merge")])
    out, err = _run(gh, capsys, code=2)
    assert not gh.merged() and out == ""
    assert "conflict" in err


def test_a_merge_github_refuses_fails_with_its_reason_and_closes_nothing(capsys: Cap):
    gh = FakeGh(_pr(), [_verdict("ready to merge")], refuse="Required status check is expected")
    out, err = _run(gh, capsys, code=1)
    assert out == "" and "Required status check is expected" in err
    assert not any(c[1:3] == ["issue", "close"] for c in gh.calls)


def test_the_branch_is_deleted_only_after_the_merge(capsys: Cap):
    gh = FakeGh(_pr(), [_verdict("ready to merge")])
    _run(gh, capsys)
    merge = next(i for i, c in enumerate(gh.calls) if c[1:3] == ["pr", "merge"])
    assert DELETE_BRANCH in gh.calls[merge:]
    refused = FakeGh(_pr(), [_verdict("ready to merge")], refuse="no")
    _run(refused, capsys, code=1)
    assert DELETE_BRANCH not in refused.calls


def test_a_branch_github_keeps_is_reported_and_the_issue_still_closes(capsys: Cap):
    gh = FakeGh(_pr(), [_verdict("ready to merge")])
    gh.keep_branch = "HTTP 403"
    out, err = _run(gh, capsys)
    assert out.split() == ["4"] and "HTTP 403" in err


def _merge_step(tmp_path: Path, code: int, out: str = "") -> tuple[int, str]:
    """Run agent-merge's shell step with merge_ready.py answering `code`; return gh's calls."""
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["merge"]["steps"]
    step = next(s for s in steps if "run" in s)
    log = tmp_path / "gh.log"
    fakes = {
        "python3": f'[ "$1" = tools/blockers.py ] && {{ echo 5; exit 0; }}\n'
        f'echo "{out}"\nexit {code}',
        "gh": f'echo "$*" >> {log}',
    }
    for name, body in fakes.items():
        (tmp_path / name).write_text(f"#!/bin/sh\n{body}\n")
        (tmp_path / name).chmod(0o755)
    env = os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "BRANCH": BRANCH}
    done = subprocess.run(["bash", "-e", "-c", step["run"]], env=env, capture_output=True)
    return done.returncode, log.read_text() if log.exists() else ""


def test_the_merge_step_starts_the_coder_on_what_the_merge_unblocked(tmp_path: Path):
    assert _merge_step(tmp_path, 0, "4") == (0, "workflow run agent-coder.yml -f issue=5\n")


def test_the_merge_step_asks_the_fixer_to_merge_main_on_a_conflict(tmp_path: Path):
    assert _merge_step(tmp_path, 2) == (0, f"workflow run agent-fixer.yml -f branch={BRANCH}\n")


def test_the_merge_step_fails_when_the_merge_fails(tmp_path: Path):
    code, calls = _merge_step(tmp_path, 1)
    assert code != 0 and calls == ""


def test_the_fixer_merges_main_into_an_agent_branch_on_request():
    fixer = yaml.safe_load(FIXER.read_text())
    assert "branch" in fixer[True]["workflow_dispatch"]["inputs"]
    job = fixer["jobs"]["on-conflict"]
    assert "workflow_dispatch" in job["if"] and "agent/" in job["if"]
    assert "git merge origin/main" in FIXER.read_text()


def test_the_fixer_accepts_a_conflict_handed_over_by_the_merge_workflow():
    """`gh workflow run` with GITHUB_TOKEN makes github-actions[bot] the actor; the action refuses
    a bot it was not told to allow, and the conflict is never resolved."""
    steps = yaml.safe_load(FIXER.read_text())["jobs"]["on-conflict"]["steps"]
    agents = [s for s in steps if "claude-code-action" in s.get("uses", "")]
    assert agents and all(s["with"]["allowed_bots"] == "github-actions[bot]" for s in agents)


def test_the_sweep_hands_every_agent_pr_in_conflict_to_the_fixer(tmp_path: Path):
    """GitHub runs no CI on a PR in conflict, so nothing else would ever wake it up."""
    workflow = yaml.safe_load(WORKFLOW.read_text())
    assert workflow[True]["schedule"]
    step = next(s for s in workflow["jobs"]["sweep"]["steps"] if "run" in s)
    prs = [
        {"headRefName": "agent/issue-4-ingest", "mergeable": "CONFLICTING"},
        {"headRefName": "agent/issue-5-search", "mergeable": "MERGEABLE"},
        {"headRefName": "docs/demo", "mergeable": "CONFLICTING"},
    ]
    log = tmp_path / "gh.log"
    gh = tmp_path / "gh"
    gh.write_text(
        f"#!/bin/sh\n[ \"$2\" = list ] && {{ echo '{json.dumps(prs)}'; exit 0; }}\n"
        f'echo "$*" >> {log}\n'
    )
    gh.chmod(0o755)
    env = os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "REPO": "o/r"}
    done = subprocess.run(["bash", "-e", "-c", step["run"]], env=env, capture_output=True)
    assert done.returncode == 0, done.stderr
    assert log.read_text().split("\n")[:-1] == [
        "workflow run agent-fixer.yml --repo o/r -f branch=agent/issue-4-ingest"
    ]
