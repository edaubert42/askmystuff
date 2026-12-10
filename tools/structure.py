"""Fail when the code outgrows the layout written in the README's `## Layout` section.

Checks that no Python file under src/ or tools/ is longer than MAX_LINES, that no folder there
holds more than MAX_MODULES modules, and that every stage of src/askmystuff/ is in the layout.
Which stage may import which is checked by `lint-imports` (pyproject.toml).

Usage: python tools/structure.py [ROOT]   (default .)
"""

import sys
from collections import Counter
from pathlib import Path

MAX_LINES = 300  # Largest file when set: tools/lesson.py, 260 lines.
MAX_MODULES = 10  # Largest folder when set: tools/, 9 modules.
CHECKED = ("src", "tools")


def problems(root: Path) -> list[str]:
    found: list[str] = []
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
