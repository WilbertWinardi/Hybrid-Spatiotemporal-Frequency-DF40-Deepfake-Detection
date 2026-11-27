"""Make `src/` and `external/` importable for every test module."""
import os
import sys

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for _sub in ("src", "external"):
    sys.path.insert(0, os.path.join(_ROOT, _sub))
