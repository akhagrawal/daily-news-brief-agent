"""Enable `python -m news_brief` execution."""

import sys

from news_brief.cli import main

if __name__ == "__main__":
    sys.exit(main())
