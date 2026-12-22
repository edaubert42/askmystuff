"""Merge an agent PR on its own once CI and the reviewer agree (docs/adr/0001-auto-merge.md).

An agent PR (`agent/*` branch) merges when every required check passed on its last commit, and
the evaluation too when the PR can change the answers (docs/adr/0002-eval-gates-auto-merge.md),
the reviewer's latest verdict came after that commit and says `ready to merge`, and it changes
nothing under `.github/`: a PR that touches the workflows waits for the owner.
After the merge it deletes the branch, closes the issues the PR names and prints them, one per line.

Usage: python3 tools/merge_ready.py BRANCH   (why it does not merge goes to stderr)
Exit 0: merged, or waiting. Exit 2: ready but in conflict with main, for the fixer to merge main.
Exit 1: GitHub refused the merge; its reason goes to stderr.
"""

import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from fnmatch import fnmatch
from typing import Any

Run = Callable[..., subprocess.CompletedProcess[str]]

REQUIRED = {"checks", "size", "secrets", "description", "review"}
# The paths that start eval.yml: a PR that touches one can change the answers.
EVALUATED = (
    *(f"src/askmystuff/{stage}/**" for stage in ("ask", "eval", "ingest", "llm", "retrieval")),
    *("src/askmystuff/db/migrations/**", "data/manuals.yaml", "eval/questions.jsonl"),
    *("eval/ci_subset.txt", ".github/workflows/eval.yml"),
)
PASSED = {"SUCCESS", "SKIPPED", "NEUTRAL"}
REVIEWER = "claude[bot]"  # REST login: a user named `claude` cannot pass for the app
_CLOSES = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?) #(\d+)", re.IGNORECASE)


def _gh(run: Run, *args: str) -> str:
    done = run(["gh", *args], capture_output=True, text=True)
    done.check_returncode()
    return done.stdout


def why_not(pr: dict[str, Any], comments: list[dict[str, Any]]) -> str | None:
    """None when the PR may merge, else the reason it waits."""
    if pr["state"] != "OPEN" or pr["isDraft"]:
        return "not an open, ready PR"
    if not pr["headRefName"].startswith("agent/"):
        return "not an agent branch: the owner merges"
    if any(f["path"].startswith(".github/") for f in pr["files"]):
        return "it changes .github/: the owner merges"
    checks = {
        c.get("name") or c.get("context"): c.get("conclusion") or c.get("state")
        for c in pr["statusCheckRollup"]
    }
    # Only the required ones: a skipped or queued fixer job also shows on the PR.
    # Told by the files, not by the check: a queued evaluation has no check until it starts.
    evaluated = any(fnmatch(f["path"], path) for f in pr["files"] for path in EVALUATED)
    needed = REQUIRED | {"eval"} if evaluated else REQUIRED
    waiting = sorted(n for n in needed if checks.get(n) not in PASSED)
    if waiting:
        return f"checks not green yet: {', '.join(waiting)}"
    verdicts = [
        c for c in comments if c["user"]["login"] == REVIEWER and c["body"].startswith("Verdict:")
    ]
    if not verdicts or verdicts[-1]["created_at"] < pr["commits"][-1]["committedDate"]:
        return "no review of the last commit yet"
    if not verdicts[-1]["body"].startswith("Verdict: ready to merge"):
        return "the reviewer asks for changes"
    return None


def main(argv: Sequence[str] | None = None, run: Run = subprocess.run) -> int:
    branch = (argv if argv is not None else sys.argv[1:])[0]
    found = json.loads(
        _gh(run, "pr", "list", "--head", branch, "--state", "open", "--json", "number")
    )
    if not found:
        print(f"{branch}: no open PR", file=sys.stderr)
        return 0
    number = str(found[0]["number"])
    fields = "number,state,isDraft,headRefName,headRefOid,mergeable,body,files,commits"
    fields += ",statusCheckRollup"
    pr = json.loads(_gh(run, "pr", "view", number, "--json", fields))
    path = f"repos/{{owner}}/{{repo}}/issues/{number}/comments?per_page=100"
    lines = _gh(run, "api", "--paginate", "--jq", ".[]", path).splitlines()
    reason = why_not(pr, [json.loads(line) for line in lines])
    if reason:
        print(f"PR #{number} not merged: {reason}", file=sys.stderr)
        return 0
    if pr["mergeable"] == "CONFLICTING":
        print(f"PR #{number} not merged: it conflicts with main", file=sys.stderr)
        return 2
    merge = ["gh", "pr", "merge", number, "--squash", "--match-head-commit", pr["headRefOid"]]
    done = run(merge, capture_output=True, text=True)
    if done.returncode:
        print(f"PR #{number} not merged: {done.stderr.strip()}", file=sys.stderr)
        return 1
    # GitHub's "delete head branches" setting skips the merges github-actions[bot] makes.
    ref = f"repos/{{owner}}/{{repo}}/git/refs/heads/{branch}"
    done = run(["gh", "api", "-X", "DELETE", ref], capture_output=True, text=True)
    if done.returncode:
        print(f"PR #{number} merged, {branch} not deleted: {done.stderr.strip()}", file=sys.stderr)
    # A merge made with GITHUB_TOKEN fires no workflow: close the issues here, for the next step.
    for issue in dict.fromkeys(_CLOSES.findall(pr["body"] or "")):
        run(
            ["gh", "issue", "close", issue, "--reason", "completed"], capture_output=True, text=True
        )
        print(issue)
    return 0


if __name__ == "__main__":
    sys.exit(main())
