"""Compatibility command: render the current manuscript figure.

The old PDF-overlay chain could restore obsolete results and erase newer labels.
The canonical builder now renders all panels from the declared current data.
Use --install to update the manuscript; otherwise only the build folder changes.
"""

import sys
from .manuscript import main as build


def main():
    build(["--figures", "6", *sys.argv[1:]])


if __name__ == "__main__":
    main()
