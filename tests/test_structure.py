import subprocess
import sys
from pathlib import Path

import pytest
import structure
import yaml
from structure import MAX_LINES, MAX_MODULES, MAX_TEST_LINES, main

ROOT = Path(__file__).parents[1]
CI = ROOT / ".github/workflows/ci.yml"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository whose README lays out its one stage, `fetch.py`, and no frozen test file."""
    monkeypatch.setattr(structure, "FROZEN_TESTS", {})
    (tmp_path / "README.md").write_text("## Layout\n\n    fetch.py\n\n## Status\n")
    _write(tmp_path / "src/askmystuff/__init__.py", 1)
    _write(tmp_path / "src/askmystuff/fetch.py", 10)
    return tmp_path


def _write(path: Path, lines: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"x = {i}\n" for i in range(lines)))


def test_a_file_over_the_line_cap_fails(repo: Path):
    _write(repo / "tools/big.py", MAX_LINES)
    assert main([str(repo)]) == 0
    _write(repo / "tools/big.py", MAX_LINES + 1)
    assert main([str(repo)]) == 1


def test_a_folder_over_the_module_cap_fails(repo: Path):
    for i in range(MAX_MODULES):
        _write(repo / f"tools/t{i}.py", 1)
    assert main([str(repo)]) == 0
    _write(repo / "tools/one_more.py", 1)
    assert main([str(repo)]) == 1


def test_a_stage_missing_from_the_readme_layout_fails(repo: Path):
    _write(repo / "src/askmystuff/ingest/__init__.py", 1)
    assert main([str(repo)]) == 1
    (repo / "README.md").write_text("## Layout\n\n    fetch.py\n    ingest/\n")
    assert main([str(repo)]) == 0


def test_a_test_file_is_not_held_to_the_source_cap(repo: Path):
    _write(repo / "tests/test_big.py", MAX_LINES + 1)
    assert main([str(repo)]) == 0


def test_a_test_file_over_the_test_cap_fails(repo: Path, capsys: pytest.CaptureFixture[str]):
    _write(repo / "tests/test_big.py", MAX_TEST_LINES)
    assert main([str(repo)]) == 0
    _write(repo / "tests/test_big.py", MAX_TEST_LINES + 1)
    assert main([str(repo)]) == 1
    out = capsys.readouterr().out
    assert f"tests/test_big.py: {MAX_TEST_LINES + 1} lines, cap {MAX_TEST_LINES}" in out
    assert "split the file by what it tests" in out


def test_a_listed_test_file_is_allowed_up_to_its_listed_size(
    repo: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setitem(structure.FROZEN_TESTS, "tests/test_big.py", MAX_TEST_LINES + 50)
    _write(repo / "tests/test_big.py", MAX_TEST_LINES + 50)
    assert main([str(repo)]) == 0
    _write(repo / "tests/test_big.py", MAX_TEST_LINES + 20)
    assert main([str(repo)]) == 0


def test_a_listed_test_file_over_its_listed_size_fails(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setitem(structure.FROZEN_TESTS, "tests/test_big.py", MAX_TEST_LINES + 50)
    _write(repo / "tests/test_big.py", MAX_TEST_LINES + 51)
    assert main([str(repo)]) == 1
    out = capsys.readouterr().out
    assert f"tests/test_big.py: {MAX_TEST_LINES + 51} lines, frozen at {MAX_TEST_LINES + 50}" in out


def test_a_listed_test_file_now_under_the_cap_fails_until_unlisted(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setitem(structure.FROZEN_TESTS, "tests/test_big.py", MAX_TEST_LINES + 50)
    _write(repo / "tests/test_big.py", MAX_TEST_LINES)
    assert main([str(repo)]) == 1
    assert "tests/test_big.py: " in capsys.readouterr().out
    monkeypatch.delitem(structure.FROZEN_TESTS, "tests/test_big.py")
    assert main([str(repo)]) == 0


def test_a_listed_test_file_that_is_gone_fails_until_unlisted(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setitem(structure.FROZEN_TESTS, "tests/test_gone.py", MAX_TEST_LINES + 50)
    assert main([str(repo)]) == 1
    assert "tests/test_gone.py: " in capsys.readouterr().out
    monkeypatch.delitem(structure.FROZEN_TESTS, "tests/test_gone.py")
    assert main([str(repo)]) == 0


def test_tests_have_no_cap_on_their_number_of_modules(repo: Path):
    for i in range(MAX_MODULES + 5):
        _write(repo / f"tests/test_{i}.py", 1)
    assert main([str(repo)]) == 0


def test_the_readme_gives_the_cap_on_test_files():
    layout = (ROOT / "README.md").read_text().partition("## Layout")[2].split("\n## ")[0]
    assert f"{MAX_TEST_LINES} lines" in layout


def test_failure_names_the_path_and_the_cap(repo: Path, capsys: pytest.CaptureFixture[str]):
    _write(repo / "src/askmystuff/fetch.py", MAX_LINES + 1)
    assert main([str(repo)]) == 1
    out = capsys.readouterr().out
    assert f"src/askmystuff/fetch.py: {MAX_LINES + 1} lines, cap {MAX_LINES}" in out


def test_this_repository_passes():
    assert main([str(ROOT)]) == 0


def test_ci_checks_the_structure_and_the_import_contract():
    steps = yaml.safe_load(CI.read_text())["jobs"]["checks"]["steps"]
    runs = [step.get("run", "") for step in steps]
    assert "python3 tools/structure.py" in runs
    assert "uv run lint-imports" in runs


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """A project with the repository's own lint config and a clean `askmystuff` package."""
    (tmp_path / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text())
    (tmp_path / "askmystuff/tracing").mkdir(parents=True)
    (tmp_path / "askmystuff/llm").mkdir()
    (tmp_path / "askmystuff/ingest").mkdir()
    (tmp_path / "askmystuff/db").mkdir()
    (tmp_path / "askmystuff/retrieval").mkdir()
    (tmp_path / "askmystuff/api").mkdir()
    (tmp_path / "askmystuff/eval").mkdir()
    for init in ("", "tracing/", "llm/", "ingest/", "db/", "retrieval/", "api/", "eval/"):
        (tmp_path / f"askmystuff/{init}__init__.py").write_text("")
    # `api`, `eval`, `mcp_server`, `retrieval`, `db`, `fetch` and `llm` are not optional layers
    (tmp_path / "askmystuff/fetch.py").write_text("")
    (tmp_path / "askmystuff/mcp_server.py").write_text("")
    (tmp_path / "askmystuff/llm/core.py").write_text(_imports("tracing"))
    (tmp_path / "askmystuff/ingest/core.py").write_text(_imports("llm"))
    return tmp_path


def _imports(stage: str) -> str:
    return f'from askmystuff import {stage}\n\n__all__ = ["{stage}"]\n'


def _tool(name: str, *args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    exe = Path(sys.executable).parent / name
    return subprocess.run([str(exe), *args], cwd=cwd, capture_output=True, text=True)


def test_a_clean_package_passes_the_contracts_and_ruff(package: Path):
    assert _tool("lint-imports", cwd=package).returncode == 0
    assert _tool("ruff", "check", "askmystuff", cwd=package).returncode == 0


def test_a_stage_importing_a_higher_one_fails_the_layers_contract(package: Path):
    (package / "askmystuff/llm/core.py").write_text(_imports("ingest"))
    result = _tool("lint-imports", cwd=package)
    assert result.returncode != 0
    assert "Stages import only the layers below them BROKEN" in result.stdout


def test_an_import_cycle_between_sibling_modules_fails(package: Path):
    (package / "askmystuff/llm/a.py").write_text("from askmystuff.llm import b\n")
    (package / "askmystuff/llm/b.py").write_text("from askmystuff.llm import a\n")
    result = _tool("lint-imports", cwd=package)
    assert result.returncode != 0
    assert "No import cycle between the modules of a package BROKEN" in result.stdout


def test_an_import_inside_a_function_fails_ruff(package: Path):
    (package / "askmystuff/llm/lazy.py").write_text("def f():\n    import json\n    return json\n")
    result = _tool("ruff", "check", "askmystuff", cwd=package)
    assert result.returncode != 0
    assert "PLC0415" in result.stdout


def test_a_function_with_six_arguments_fails_ruff(package: Path):
    (package / "askmystuff/llm/wide.py").write_text("def f(a, b, c, d, e, g):\n    return a\n")
    result = _tool("ruff", "check", "askmystuff", cwd=package)
    assert result.returncode != 0
    assert "PLR0913" in result.stdout


def test_a_function_of_complexity_eleven_fails_ruff(package: Path):
    branches = "".join(f"    if x == {i}:\n        return {i}\n" for i in range(10))
    (package / "askmystuff/llm/tangled.py").write_text(f"def f(x):\n{branches}    return x\n")
    result = _tool("ruff", "check", "askmystuff", cwd=package)
    assert result.returncode != 0
    assert "C901" in result.stdout
