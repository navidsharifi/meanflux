"""Command-line entry point, `python -m tools.figures`."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from tools.figures import FIGURES, OUTPUT, render


def main(arguments: Sequence[str] | None = None) -> int:
    """Write the data of the selected figures.

    Args:
        arguments: Command-line arguments, `sys.argv[1:]` by default.

    Returns:
        The exit code, 0 on success.
    """
    parser = argparse.ArgumentParser(description="Write the data of the site figures.")
    parser.add_argument("names", nargs="*", choices=[[], *FIGURES], default=None)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args(arguments)
    for path in render(options.output, options.names or None):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
