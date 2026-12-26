"""Support ``python -m mlops`` without relying on the repository's run.py."""

from mlops.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
