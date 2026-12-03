"""`python -m fnt.assistant ...` is `fnt assistant ...` (cli.py)."""
import sys

from fnt.assistant.cli import main

if __name__ == "__main__":
    sys.exit(main())
