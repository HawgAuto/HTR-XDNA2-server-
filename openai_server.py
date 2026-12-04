#!/usr/bin/env python3
"""Top-level launcher for HTR-XDNA Server."""
import importlib.util
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_THIS, "src")
# Put src/ ahead of this directory so sibling modules resolve, and load the real
# server under a distinct module name to avoid a name collision with this file.
if _SRC in sys.path:
    sys.path.remove(_SRC)
sys.path.insert(0, _SRC)


def _load():
    path = os.path.join(_SRC, "openai_server.py")
    spec = importlib.util.spec_from_file_location("htr_xdna_server_main", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["htr_xdna_server_main"] = mod
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    _load().main()
