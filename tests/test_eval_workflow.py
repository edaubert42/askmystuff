"""The evaluation of a pull request (.github/workflows/eval.yml), its steps run with fake tools."""

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[1]
TEXT = (ROOT / ".github/workflows/eval.yml").read_text()
WORKFLOW = yaml.safe_load(TEXT)
STEPS: list[dict[str, Any]] = WORKFLOW["jobs"]["eval"]["steps"]
BASELINE = "eval/results/baseline-ci.jsonl"


def _index(text: str) -> int:
    """The only step whose command or action holds `text`."""
    (found,) = [i for i, s in enumerate(STEPS) if text in s.get("run", "") + s.get("uses", "")]
    return found


def _run(tmp_path: Path, text: str, uv: str = "exit 0", **env: str) -> tuple[int, list[str]]:
    """Run a step as GitHub does (`bash -e`) in `tmp_path`; its exit code and the tools' calls."""
    log, tools = tmp_path / "calls.log", tmp_path / "bin"
    tools.mkdir()
    for name, body in {"uv": uv, "docker": "exit 0", "sleep": "exit 0", "gh": "exit 0"}.items():
        (tools / name).write_text(f'#!/bin/bash\necho "{name} $*" >> {log}\n{body}\n')
        (tools / name).chmod(0o755)
    path = {"PATH": f"{tools}:{os.environ['PATH']}"}
    done = subprocess.run(
        ["bash", "-e", "-c", STEPS[_index(text)]["run"]], env=os.environ | path | env, cwd=tmp_path
    )
    return done.returncode, log.read_text().splitlines()


@pytest.mark.parametrize(
    "changed",
    [
        *(f"src/askmystuff/{stage}/**" for stage in ("ingest", "retrieval", "ask", "llm", "eval")),
        *("data/manuals.yaml", "eval/questions.jsonl", "eval/ci_subset.txt"),
    ],
)
def test_a_pull_request_that_can_change_the_answers_is_evaluated(changed: str):
    assert changed in WORKFLOW[True]["pull_request"]["paths"]  # PyYAML reads the key `on` as True
    assert (ROOT / changed.removesuffix("/**")).exists()


@pytest.mark.parametrize(
    ("event", "baseline", "compared"),
    [
        ("pull_request", True, True),
        ("pull_request", False, False),  # until the first one is committed
        ("workflow_dispatch", True, False),  # the run that makes the next baseline
    ],
)
def test_both_modes_of_the_subset_are_compared_with_the_baseline(
    event: str, baseline: bool, compared: bool, tmp_path: Path
):
    (tmp_path / BASELINE).parent.mkdir(parents=True)
    if baseline:
        (tmp_path / BASELINE).touch()
    code, (call,) = _run(tmp_path, "eval.run", EVENT=event, BASELINE=BASELINE)
    assert code == 0 and "--subset ci" in call and "--comment comment.md" in call
    assert "--mode" not in call  # both by default
    assert (f"--compare {BASELINE}" in call) is compared
    assert WORKFLOW["jobs"]["eval"]["env"]["BASELINE"] == BASELINE


def test_a_drop_fails_the_check_and_is_still_commented(tmp_path: Path):
    code, _ = _run(tmp_path, "eval.run", uv="exit 1", EVENT="pull_request", BASELINE=BASELINE)
    assert code == 1
    comment = STEPS[_index("gh pr comment")]
    assert comment["if"].startswith("always() && github.event_name == 'pull_request'")
    assert "--body-file comment.md" in comment["run"]


def test_the_ingestion_covers_the_subset_without_the_car_even_when_its_link_is_dead(tmp_path: Path):
    (tmp_path / "eval").mkdir()
    subset = (ROOT / "eval/ci_subset.txt").read_text()
    (tmp_path / "eval/ci_subset.txt").write_text(subset)
    dead_link = '[[ "$*" != *askmystuff.fetch* ]]'
    code, calls = _run(tmp_path, "askmystuff.ingest", uv=dead_link, DB="db")
    assert code == 0
    assert calls[-1] == "sleep 65"  # the minute's 100 texts are spent: the questions need theirs
    (ingest,) = [c for c in calls if "askmystuff.ingest" in c]
    asked = {line.rsplit("-", 1)[0] for line in subset.split()}
    assert set(ingest.split("askmystuff.ingest ")[1].split()) == asked
    assert "dacia-duster" not in asked


def test_the_embeddings_are_kept_whatever_happens_next():
    """The free tier embeds 1,000 texts a day: neither a drop nor a push may waste them."""
    assert _index("askmystuff.ingest") < _index("actions/cache/save@") < _index("eval.run")
    assert WORKFLOW["concurrency"]["cancel-in-progress"] is False


def test_the_results_are_left_to_commit_as_the_baseline():
    upload = STEPS[_index("actions/upload-artifact@")]
    assert "workflow_dispatch" in WORKFLOW[True]
    assert upload["with"] == {"name": "eval-results", "path": "out/"}
    assert upload["if"].startswith("always()")
    assert "--out out" in STEPS[_index("eval.run")]["run"]
