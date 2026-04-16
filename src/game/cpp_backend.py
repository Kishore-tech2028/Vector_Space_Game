from __future__ import annotations

import importlib
from typing import Any


def load_cpp_engine() -> Any | None:
    """Load optional C++ backend module if it exists in the environment."""
    try:
        return importlib.import_module("cpp_engine")
    except ImportError:
        return None
