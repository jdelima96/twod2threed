"""Command-line interface for 2DTo3D.

Modes::

    twod2threed utils {cells,compare,relax,stack}
    twod2threed workflow

Each group defines its own parser in ``utils/cli.py`` and
``workflow/cli.py``; this module only assembles them.
"""

from __future__ import annotations

import argparse

from . import __version__
from .utils import cli as utils_cli
from .workflow import cli as workflow_cli

BANNER = r"""
     ____     _ _____    _____     _ 
    |___ \ __| |_   _|__|___ /  __| |
      __) / _` | | |/ _ \ |_ \ / _` |
     / __/ (_| | | | (_) |__) | (_| |
    |_____\__,_| |_|\___/____/ \__,_|
"""

def build_parser() -> argparse.ArgumentParser:
    """Build the main command-line argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Transform layered 2D structures into 3D structures "
            "and perform structure analysis."
        )
    )

    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="show the version of the package and exit.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    workflow_cli.register(subparsers)
    utils_cli.register(subparsers)

    return parser

def main() -> None:
    """Run the command-line interface."""

    print(BANNER.strip("\n"))
    print(f"\nversion: {__version__}\n")

    parser = build_parser()
    args = parser.parse_args()
    args.handler(args)

if __name__ == "__main__":
    main()
