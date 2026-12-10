"""Usage: uv run python -m askmystuff.db migrate"""

import sys
from collections.abc import Sequence

from askmystuff.db import DatabaseError, connect, migrate


def main(argv: Sequence[str]) -> int:
    if list(argv) != ["migrate"]:
        print("usage: python -m askmystuff.db migrate", file=sys.stderr)
        return 2
    try:
        with connect() as conn:
            applied = migrate(conn)
    except DatabaseError as error:
        print(error, file=sys.stderr)
        return 1
    print("applied: " + ", ".join(applied) if applied else "nothing to apply")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
