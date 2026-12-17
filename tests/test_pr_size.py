import subprocess
from pathlib import Path

import pytest
import yaml
from pr_size import CODE_LIMIT, TEST_LIMIT, main

CI = Path(__file__).parents[1] / ".github/workflows/ci.yml"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A git repository with one commit on main and a branch `work` checked out."""
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "ada@example.org")
    _git(tmp_path, "config", "user.name", "Ada Martin")
    (tmp_path / "README.md").write_text("askmystuff\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "start")
    _git(tmp_path, "checkout", "-q", "-b", "work")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _commit(repo: Path, files: dict[str, int]) -> None:
    for name, lines in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"line {i}\n" for i in range(lines)))
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "work")


def test_code_and_tests_are_each_counted_against_their_own_limit(repo: Path):
    _commit(repo, {"src/a.py": CODE_LIMIT, "tests/test_a.py": TEST_LIMIT})
    assert main(["main"]) == 0
    _commit(repo, {"src/b.py": 1})
    assert main(["main"]) == 1  # one line of code too many; the tests leave no room
    _git(repo, "reset", "-q", "--hard", "HEAD~1")
    _commit(repo, {"tests/test_b.py": 1})
    assert main(["main"]) == 1  # one line of tests too many; the code leaves no room


def test_lock_files_are_not_counted(repo: Path):
    _commit(repo, {"src/a.py": CODE_LIMIT, "uv.lock": 900, "frontend/package-lock.json": 900})
    assert main(["main"]) == 0


def test_failure_prints_both_counts_and_both_limits(repo: Path, capsys: pytest.CaptureFixture[str]):
    _commit(repo, {"src/a.py": CODE_LIMIT + 50, "tests/test_a.py": 100})
    assert main(["main"]) == 1
    out = capsys.readouterr().out
    assert f"{CODE_LIMIT + 50} lines of code (limit {CODE_LIMIT})" in out
    assert f"100 lines of tests (limit {TEST_LIMIT})" in out


def _skip_line(name: str) -> str:
    return f"{name} = [1,2]  # fmt: skip\n"


def test_a_new_fmt_skip_line_fails_and_names_the_file(
    repo: Path, capsys: pytest.CaptureFixture[str]
):
    (repo / "src").mkdir()
    (repo / "src/a.py").write_text("x = 1\n" + _skip_line("y"))
    (repo / "src/b.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "work")
    assert main(["main"]) == 1
    out = capsys.readouterr().out
    assert "src/a.py" in out
    assert "src/b.py" not in out


def test_a_fmt_skip_line_that_is_moved_or_removed_does_not_fail(repo: Path):
    (repo / "a.py").write_text(_skip_line("y") + "x = 1\n")
    (repo / "b.py").write_text("z = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "branch", "-f", "main", "HEAD")
    (repo / "a.py").write_text("x = 1\nw = 2\n" + _skip_line("y"))  # moved within a file
    _git(repo, "commit", "-q", "-am", "move")
    assert main(["main"]) == 0
    (repo / "a.py").write_text("x = 1\n")
    (repo / "b.py").write_text(_skip_line("y"))  # moved to another file
    _git(repo, "commit", "-q", "-am", "move across")
    assert main(["main"]) == 0
    (repo / "b.py").write_text("z = 1\n")  # removed
    _git(repo, "commit", "-q", "-am", "remove")
    assert main(["main"]) == 0


def test_a_line_that_only_mentions_fmt_skip_is_not_counted(repo: Path):
    (repo / "a.py").write_text('x = "# fmt: skip is a marker"\n')
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "work")
    assert main(["main"]) == 0


def test_ci_runs_the_check_on_pull_requests_unless_labeled_big_ok():
    workflow = yaml.safe_load(CI.read_text())
    job = workflow["jobs"]["size"]
    assert "pull_request" in job["if"]
    run = "\n".join(step.get("run", "") for step in job["steps"])
    assert "tools/pr_size.py" in run
    assert "big-ok" in run


def test_ci_counts_from_the_merge_commit_parent_so_a_newer_main_is_not_counted(repo: Path):
    start = subprocess.run(
        ["git", "rev-parse", "main"], check=True, capture_output=True, text=True
    ).stdout.strip()
    _commit(repo, {"src/a.py": CODE_LIMIT})
    _git(repo, "checkout", "-q", "main")
    _commit(repo, {"src/other.py": CODE_LIMIT})  # another PR merged after this one started
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge ref", "work")  # what CI checks out
    assert main([start]) == 1
    assert main(["HEAD^1"]) == 0
    step = next(s for s in yaml.safe_load(CI.read_text())["jobs"]["size"]["steps"] if "run" in s)
    assert step["env"]["BASE"] == "HEAD^1"
