"""Usage: uv run python -m askmystuff.ingest [slug ...]"""

import sys

from askmystuff.ingest import main

if __name__ == "__main__":
    sys.exit(main())
