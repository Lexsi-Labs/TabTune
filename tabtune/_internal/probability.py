"""Shared numerics for probabilities combined in log space.

Log-space combiners (geometric pooling, log-linear stacking, the log-loss
diversity decomposition) take ``log(p)`` of member probabilities. A member that
outputs exact zeros (random forests, members missing a class) would add
``log(1e-15) = -34.5`` to a class's pooled logit with the old floor, so these
paths share one floor of ``1e-7``. Existing temperature code keeps its own
constants so that its outputs do not change.
"""

from __future__ import annotations

import numpy as np

#: Floor applied to probabilities before taking logs in log-space combiners.
LOG_FLOOR = 1e-7


def log_probs(probas, floor: float = LOG_FLOOR) -> np.ndarray:
    """``log(clip(p, floor, 1))`` as float64."""
    return np.log(np.clip(np.asarray(probas, dtype=float), floor, 1.0))
