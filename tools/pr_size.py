"""Fail when a PR is bigger than CLAUDE.md allows, or adds a new `# fmt: skip`.

Counts added plus deleted lines between BASE and HEAD: the lines under `tests/` apart from all
the others, each against its own limit. Lock files are generated and not counted.
A diff that adds more lines ending in `# fmt: skip` than it removes fails too: the marker hides
a line from the formatter, and a PR must not use it to get around the style.
The owner's `big-ok` label skips the check (see the `size` job in ci.yml).

Usage: python tools/pr_size.py [BASE]   (default origin/main)
"""

import subprocess
import sys
from collections import Counter

CODE_LIMIT = 200
TEST_LIMIT = 400
IGNORED = {"uv.lock", "frontend/package-lock.json"}
FORMAT_OFF = "# fmt: skip"


def _git_diff(base: str, *options: str) -> str:
    return subprocess.run(
        ["git", "diff", *options, f"{base}...HEAD"], check=True, capture_output=True, text=True
    ).stdout


def changed_lines(base: str) -> tuple[int, int]:
    """The changed lines of code and the changed lines of tests."""
    code = tests = 0
    for line in _git_diff(base, "--numstat").splitlines():
        added, deleted, path = line.split("\t", 2)
        if path in IGNORED or added == "-":  # "-" marks a binary file.
            continue
        if path.startswith("tests/"):
            tests += int(added) + int(deleted)
        else:
            code += int(added) + int(deleted)
    return code, tests


def new_format_off(base: str) -> dict[str, int]:
    """The files that gain `# fmt: skip` lines, with the net count, when the PR gains some."""
    net: Counter[str] = Counter()
    path, in_hunk = "", False
    for line in _git_diff(base, "--unified=0").splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
        elif line.startswith("+++ "):
            if not in_hunk:
                path = line[len("+++ ") :].removeprefix("b/")
        elif line.startswith("@@"):
            in_hunk = True
        elif in_hunk and line[:1] in "+-" and line[1:].rstrip().endswith(FORMAT_OFF):
            net[path] += 1 if line[0] == "+" else -1
    if sum(net.values()) <= 0:
        return {}
    return {path: count for path, count in net.items() if count > 0}


def main(argv: list[str]) -> int:
    base = argv[0] if argv else "origin/main"
    code, tests = changed_lines(base)
    status = 0
    if code > CODE_LIMIT or tests > TEST_LIMIT:
        print(
            f"PR size: {code} lines of code (limit {CODE_LIMIT}), "
            f"{tests} lines of tests (limit {TEST_LIMIT}); lock files not counted."
        )
        print("Split the work into smaller issues, or the owner labels the PR `big-ok`.")
        status = 1
    skipped = new_format_off(base)
    if skipped:
        print(f"PR adds `{FORMAT_OFF}` lines, in: {', '.join(sorted(skipped))}.")
        print("Let the formatter format them, or move the line instead of adding one.")
        status = 1
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
