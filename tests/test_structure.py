from pathlib import Path

import pytest
import yaml
from structure import MAX_LINES, MAX_MODULES, main

ROOT = Path(__file__).parents[1]
CI = ROOT / ".github/workflows/ci.yml"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository whose README lays out its one stage, `fetch.py`."""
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


def test_files_outside_src_and_tools_are_not_checked(repo: Path):
    _write(repo / "tests/test_big.py", MAX_LINES + 1)
    assert main([str(repo)]) == 0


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
