"""Fail when the code outgrows the layout written in the README's `## Layout` section.

Checks that no Python file under src/ or tools/ is longer than MAX_LINES, that no folder there
holds more than MAX_MODULES modules, that no file under tests/ is longer than MAX_TEST_LINES
(unless frozen in FROZEN_TESTS), and that every stage of src/askmystuff/ is in the layout.
Which stage may import which is checked by `lint-imports` (pyproject.toml).

Usage: python tools/structure.py [ROOT]   (default .)
"""

import sys
from collections import Counter
from pathlib import Path

MAX_LINES = 300  # Largest file when set: tools/lesson.py, 260 lines.
MAX_MODULES = 10  # Largest folder when set: tools/, 9 modules.
CHECKED = ("src", "tools")
MAX_TEST_LINES = 600  # Twice MAX_LINES. A test file has no cap on the modules of its folder.
# Test files already over MAX_TEST_LINES, frozen at their size. The list only shrinks: split the
# file by what it tests, then remove its entry.
FROZEN_TESTS = {"tests/test_api.py": 890}


def test_file_problems(root: Path) -> list[str]:
    found: list[str] = []
    advice = "split the file by what it tests"
    for path in sorted((root / "tests").rglob("*.py")):
        name = path.relative_to(root).as_posix()
        lines = len(path.read_text().splitlines())
        frozen = FROZEN_TESTS.get(name)
        if frozen is None and lines > MAX_TEST_LINES:
            found.append(f"{name}: {lines} lines, cap {MAX_TEST_LINES}; {advice}")
        elif frozen is not None and lines > frozen:
            found.append(f"{name}: {lines} lines, frozen at {frozen}; {advice}")
        elif frozen is not None and lines <= MAX_TEST_LINES:
            found.append(
                f"{name}: {lines} lines, under the cap {MAX_TEST_LINES}; "
                "remove its entry from FROZEN_TESTS in tools/structure.py"
            )
    for name in sorted(FROZEN_TESTS):
        if not (root / name).is_file():
            found.append(f"{name}: listed in FROZEN_TESTS but gone; remove its entry")
    return found


def problems(root: Path) -> list[str]:
    found: list[str] = test_file_problems(root)
    modules: Counter[Path] = Counter()
    for top in CHECKED:
        for path in sorted((root / top).rglob("*.py")):
            lines = len(path.read_text().splitlines())
            if lines > MAX_LINES:
                found.append(f"{path.relative_to(root)}: {lines} lines, cap {MAX_LINES}")
            modules[path.parent] += 1
    for folder, count in sorted(modules.items()):
        if count > MAX_MODULES:
            found.append(f"{folder.relative_to(root)}/: {count} modules, cap {MAX_MODULES}")
    layout = (root / "README.md").read_text().partition("## Layout")[2].split("\n## ")[0]
    for stage in sorted((root / "src/askmystuff").iterdir()):
        name = f"{stage.name}/" if stage.is_dir() else stage.name
        if stage.name not in {"__init__.py", "__pycache__"} and name not in layout:
            found.append(f"{stage.relative_to(root)}: not in the README's Layout section")
    return found


def main(argv: list[str]) -> int:
    found = problems(Path(argv[0] if argv else "."))
    for problem in found:
        print(problem)
    if found:
        print("Split the file or the folder, and keep the README's Layout section up to date.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
