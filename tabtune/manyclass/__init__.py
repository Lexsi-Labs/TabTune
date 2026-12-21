"""Many-class classification for class-capped models (output codes).

    from tabtune.manyclass import ECOCClassifier
    ECOCClassifier(base="TabPFN").fit(X, y)    # 30 classes on a 10-class head

Nothing heavy is imported at module import time.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "ECOCClassifier": (".ecoc", "ECOCClassifier"),
    "make_codebook": (".ecoc", "make_codebook"),
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module 'tabtune.manyclass' has no attribute {name!r}") from None
    value = getattr(importlib.import_module(module_name, __name__), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
