"""Module entry point for python -m amane."""

import sys

from amane.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
