"""Convenience root launcher for `python main.py [--mock]`."""

import sys

from smallerlm.main import main

if __name__ == "__main__":
    sys.exit(main())
