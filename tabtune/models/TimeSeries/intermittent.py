"""Intermittent-demand baselines behind the adapter interface.

Statistical methods for series with many zero periods (spare parts, slow
movers). They need no weights or network and are registered beside the
classic baselines in :mod:`tabtune.registry.TimeSeriesCatalog`.

=========  ==================================================================
Croston    Separate SES of non-zero demand sizes ``z`` and inter-demand
           intervals ``p``; forecast ``z / p`` (Croston, 1972, Oper. Res. Q.
           23(3), Eq. (13)-(14)).
CrostonSBA Syntetos-Boylan approximation: ``(1 - alpha / 2) z / p`` removes
           Croston's positive bias (Syntetos & Boylan, 2005, IJF 21(2), Eq. (6)).
TSB        Teunter-Syntetos-Babai: SES of the demand *probability* updated
           every period (``beta``) and of sizes (``alpha``); forecast
           ``pi * z`` (Teunter, Syntetos & Babai, 2011, EJOR 214(3), Eq. (5)-(7)).
ADIDA      Aggregate-disaggregate: SES on non-overlapping temporal buckets of
           ``aggregation_level`` periods, disaggregated equally
           (Nikolopoulos et al., 2011, JORS 62(3)).
=========  ==================================================================

``model_params``: ``alpha`` (size smoothing, default 0.1), ``beta`` (TSB
probability smoothing, default 0.1), ``aggregation_level`` (ADIDA bucket
size; default the rounded mean inter-demand interval). The forecast is flat
over the horizon. Prediction intervals are Gaussian with the in-sample RMSE of
the flat forecast and clipped at zero for non-negative histories (an
engineering approximation; intermittent demand is not Gaussian). Missing
values are skipped.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .base import AdapterOutput
from .baselines import _BaselineAdapter

if TYPE_CHECKING:
    from ...config.schemas import ForecastConfig
    from ...TimeSeries.schema import TimeSeriesPanel

__all__ = [
    "CrostonAdapter",
    "CrostonSBAAdapter",
    "TSBAdapter",
    "ADIDAAdapter",
    "croston",
    "tsb",
    "adida",
]


def _observed(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=float)[~np.isnan(np.asarray(values, dtype=float))]


def croston(values: np.ndarray, alpha: float = 0.1, *, sba: bool = False) -> float:
    """Croston (or SBA) per-period demand rate of ``values`` (NaN skipped).

    Initialisation uses the first non-zero demand and its position (+1) as
    the first interval. Returns ``0.0`` for an all-zero history.
    """
    d = _observed(values)
    nz = np.flatnonzero(d != 0)
    if nz.size == 0:
        return 0.0
    z = float(d[nz[0]])
    p = float(nz[0] + 1)
    for prev, cur in zip(nz[:-1], nz[1:], strict=True):
        z += alpha * (d[cur] - z)  # Eq. (13), Croston 1972
        p += alpha * ((cur - prev) - p)  # Eq. (14)
    rate = z / p
    return float((1.0 - alpha / 2.0) * rate if sba else rate)


def tsb(values: np.ndarray, alpha: float = 0.1, beta: float = 0.1) -> float:
    """Teunter-Syntetos-Babai per-period demand rate (NaN skipped)."""
    d = _observed(values)
    nz = d != 0
    if not nz.any():
        return 0.0
    first = int(np.argmax(nz))
    z = float(d[first])
    prob = float(nz.mean())
    for t in range(first + 1, len(d)):
        if nz[t]:
            prob += beta * (1.0 - prob)  # Eq. (6), Teunter et al. 2011
            z += alpha * (d[t] - z)  # Eq. (5)
        else:
            prob += beta * (0.0 - prob)
    return float(prob * z)  # Eq. (7)


def _ses_level(x: np.ndarray, alpha: float) -> float:
    level = float(x[0])
    for v in x[1:]:
        level += alpha * (float(v) - level)
    return level


def adida(values: np.ndarray, alpha: float = 0.1, aggregation_level: int | None = None) -> float:
    """ADIDA per-period demand rate (NaN skipped).

    The history is cut into non-overlapping buckets of ``aggregation_level``
    periods aligned to its end (leading remainder dropped), SES is run on the
    bucket totals and the level is divided by the bucket size.
    """
    d = _observed(values)
    nz = np.flatnonzero(d != 0)
    if nz.size == 0:
        return 0.0
    if aggregation_level is None:
        intervals = np.diff(np.concatenate([[-1], nz]))
        aggregation_level = max(int(round(float(np.mean(intervals)))), 1)
    k = int(aggregation_level)
    usable = (len(d) // k) * k
    if usable == 0:
        return float(d.mean())
    buckets = d[len(d) - usable:].reshape(-1, k).sum(axis=1)
    return float(_ses_level(buckets, alpha) / k)


class _IntermittentAdapter(_BaselineAdapter):
    """Shared machinery: float smoothing parameters and non-negative intervals."""

    known_params: tuple[str, ...] = ("season_length",)
    float_params: tuple[str, ...] = ("alpha",)

    def __init__(self, spec: Any, **kwargs: Any) -> None:
        from ...registry.errors import ConfigError

        params = dict(kwargs.pop("model_params", None) or {})
        floats = {k: params.pop(k) for k in self.float_params if k in params}
        super().__init__(spec, model_params=params, **kwargs)
        for key, value in floats.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not 0.0 < float(value) <= 1.0:
                raise ConfigError(
                    f"{spec.name} model_params[{key!r}] must be a number in (0, 1], got {value!r}."
                )
            self.model_params[key] = float(value)

    def _param(self, key: str, default: float) -> float:
        return float(self.model_params.get(key, default))

    def _rate(self, values: np.ndarray) -> float:
        raise NotImplementedError

    def _point_and_sigma(self, values, horizon, season):
        rate = self._rate(values)
        observed = _observed(values)
        sigma = float(np.sqrt(np.mean((observed - rate) ** 2))) if observed.size else 0.0
        return np.full(horizon, rate), np.full(horizon, sigma)

    def forecast(self, panel: TimeSeriesPanel, config: ForecastConfig) -> AdapterOutput:
        out = super().forecast(panel, config)
        if out.quantiles is None:
            return out
        quantiles = np.array(out.quantiles)
        for i, raw in enumerate(panel.values):
            observed = _observed(raw)
            if observed.size and observed.min() >= 0:
                quantiles[i] = np.clip(quantiles[i], 0.0, None)
        return AdapterOutput(point=out.point, quantiles=quantiles)


class CrostonAdapter(_IntermittentAdapter):
    """Croston's method (``model_params['alpha']``, default 0.1)."""

    def _rate(self, values):
        return croston(values, self._param("alpha", 0.1))


class CrostonSBAAdapter(_IntermittentAdapter):
    """Syntetos-Boylan approximation of Croston's method."""

    def _rate(self, values):
        return croston(values, self._param("alpha", 0.1), sba=True)


class TSBAdapter(_IntermittentAdapter):
    """Teunter-Syntetos-Babai (``alpha`` sizes, ``beta`` probability; defaults 0.1)."""

    float_params = ("alpha", "beta")

    def _rate(self, values):
        return tsb(values, self._param("alpha", 0.1), self._param("beta", 0.1))


class ADIDAAdapter(_IntermittentAdapter):
    """ADIDA with SES (``alpha``) on buckets of ``aggregation_level`` periods."""

    known_params = ("season_length", "aggregation_level")

    def _rate(self, values):
        level = self.model_params.get("aggregation_level")
        return adida(values, self._param("alpha", 0.1), int(level) if level else None)
