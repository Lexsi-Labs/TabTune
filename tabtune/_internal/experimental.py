"""One-line runtime notice for experimental options.

Every opt-in option whose evidence is "promising, not proven" logs a single
``[<scope>] experimental: <name>`` line at INFO level when it is used (once per
fit or call), so that logs show which results depend on experimental code.
"""

from __future__ import annotations

import logging

_logger = logging.getLogger("tabtune.experimental")


def experimental_notice(scope: str, name: str, detail: str = "",
                        logger: logging.Logger | None = None) -> None:
    """Log ``[scope] experimental: name (detail)`` once, at INFO level."""
    (logger or _logger).info("[%s] experimental: %s%s", scope, name,
                             f" ({detail})" if detail else "")
