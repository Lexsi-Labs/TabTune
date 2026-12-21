# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# TabTune vendoring note: this is upstream ``text/translation.py`` cut down to its data types
# (``StatementType``, ``Statement``, ``ItemTranslation``, ``ForecastTexts``), which are verbatim.
# Upstream's ``Translator``/``TranslationError`` (free text -> statements through an LLM) are removed,
# with ``_prompt.py``, ``_reply.py``, ``bedrock.py`` and ``prompts/``: TabTune never calls an LLM, so the
# statements are written by the caller. The module docstring, the unused imports and the docstrings and
# messages below that told the reader to translate (again) changed accordingly; the code did not.

"""The statements a Chronos-3 text checkpoint was trained to read: a ``ForecastTexts`` holds, per item, the
``Statement``s about its forecast window (written by the caller), which can be inspected, edited and saved before
``Chronos3Pipeline.predict_df`` (or TabTune's ``TimeSeriesPipeline.predict(text=...)``) uses it."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

__all__ = [
    "ForecastTexts",
    "ItemTranslation",
    "Statement",
    "StatementType",
]

#: What a statement says happens. A position row's learned tag is its type's index here.
StatementType = Literal[
    "spike",
    "jump",
    "level_shift",
    "mean_trend",
    "volatility_regime",
    "volatility_burst",
    "periodic_volatility",
    "seasonality",
    "amplitude_trend",
    "censor",
    "waypoint",
]


@dataclass(frozen=True)
class Statement:
    """One thing the text says happens to a series."""

    #: The sentence the model reads.
    sentence: str
    type: StatementType
    #: The column it is about; None: the item's targets.
    variate: str | None = None
    #: Where it happens: (first, last) steps, inclusive, counted from the forecast start (0: the first forecast step,
    #: -1: the last context step). Empty: not located; a bound (censor) without episodes holds throughout.
    episodes: tuple[tuple[int, int], ...] = ()
    #: A seasonality's period, in steps.
    period_steps: int | None = None
    #: Steps where a seasonality is at a low: the episodes holding one (or a whole number of periods away) are its
    #: lows, the others its highs.
    lows: tuple[int, ...] = ()
    #: Raw values the sentence says the series reaches (scale hints).
    value_hints: tuple[float, ...] = ()
    #: A bound's level in the series' units: the forecast is clipped at it where the bound holds in the forecast
    #: window. None: not clipped.
    floor: float | None = None
    ceiling: float | None = None

    def __post_init__(self) -> None:
        if self.type not in get_args(StatementType):
            raise ValueError(f"unknown statement type {self.type!r}; one of {get_args(StatementType)}")
        if self.period_steps is not None and not self.period_steps > 0:
            raise ValueError(f"period_steps must be positive, found {self.period_steps}")
        if any(first > last for first, last in self.episodes):
            raise ValueError(f"an episode's first step is after its last: {self.episodes}")
        if self.floor is not None and self.ceiling is not None and self.floor > self.ceiling:
            raise ValueError(f"floor {self.floor} is above ceiling {self.ceiling}")


@dataclass(frozen=True)
class ItemTranslation:
    """The statements of one item (a target, possibly with covariates), valid for one forecast window."""

    #: Last context timestamp; statements count steps from the step after it.
    cutoff: pd.Timestamp
    statements: tuple[Statement, ...] = ()


@dataclass
class ForecastTexts:
    """The statements for the items of one forecast, keyed by ``str(item_id)``.

    Valid for one ``freq``, ``prediction_length`` and a cutoff per item; ``predict_df`` raises on a df that differs in
    any of them. Items absent from ``items`` are forecast without text.
    """

    freq: str
    prediction_length: int
    #: the text version it is in (``Chronos3TextConfig.text_version``)
    text_version: int
    items: dict[str, ItemTranslation] = field(default_factory=dict)
    #: ``item_id`` -> why it has no statements (kept for upstream's saved format); these items are forecast without text
    failures: dict[str, str] = field(default_factory=dict)

    def check_window(self, *, freq: str, prediction_length: int, item_ids: np.ndarray, cutoffs: np.ndarray) -> None:
        """Raise ``ValueError`` unless these statements hold for the forecast window of ``predict_df``: the same
        frequency (compared as offsets, so "D" and "1D" match) and ``prediction_length``, and for each of its items, the
        cutoff in ``cutoffs`` (aligned with ``item_ids``)."""
        if to_offset(freq) != to_offset(self.freq) or prediction_length != self.prediction_length:
            raise ValueError(
                f"the text was written for freq={self.freq!r}, prediction_length={self.prediction_length}, but the "
                f"forecast has freq={freq!r}, prediction_length={prediction_length}; write it for this window"
            )
        ids = [str(i) for i in item_ids]
        if unknown := sorted(set(self.items) - set(ids)):
            raise ValueError(f"text for {len(unknown)} item(s) not in the df, e.g. {unknown[0]!r}")
        moved = [
            (i, c) for i, c in zip(ids, pd.DatetimeIndex(cutoffs)) if i in self.items and self.items[i].cutoff != c
        ]
        if moved:
            item_id, cutoff = moved[0]
            raise ValueError(
                f"{len(moved)} item(s) end at another timestamp than when their text was written, e.g. {item_id!r}: "
                f"{self.items[item_id].cutoff} then, {cutoff} now; their statements would land on the wrong steps. "
                "Write their statements for this window."
            )

    def save(self, path: str | Path) -> None:
        """Write as JSON."""
        items = {item_id: {**asdict(item), "cutoff": item.cutoff.isoformat()} for item_id, item in self.items.items()}
        data = {**asdict(self), "items": items}
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "ForecastTexts":
        """Read what ``save`` wrote."""
        data = json.loads(Path(path).read_text())

        def statement(d: dict[str, Any]) -> Statement:
            episodes = tuple((a, b) for a, b in d["episodes"])
            return Statement(
                **{**d, "episodes": episodes, "lows": tuple(d["lows"]), "value_hints": tuple(d["value_hints"])}
            )

        items = {
            item_id: ItemTranslation(
                cutoff=pd.Timestamp(d["cutoff"]),
                statements=tuple(statement(s) for s in d["statements"]),
            )
            for item_id, d in data["items"].items()
        }
        return cls(**{**data, "items": items})
