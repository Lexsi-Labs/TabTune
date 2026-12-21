"""Adverse-action reason codes from Shapley attributions.

Lenders must tell applicants the principal reasons for an adverse decision
(US ECOA / Regulation B, 12 CFR 1002.9(b)(2), and its official commentary; the
CFPB's Circular 2022-03 confirms this applies to complex models). This module
turns per-row Shapley values into ranked, human-readable reason codes and
checks that they are *faithful*: deleting the cited features must move the
score more than deleting random ones (a deletion test in the spirit of
Samek et al., 2017, and Hooker et al., 2019).

Example::

    ex = ICLExplainer(model, removal="impute").fit(X_train, y_train)
    gen = ReasonCodeGenerator(ex, mapping={"debt_ratio": {"code": "R07",
                              "text": "Debt-to-income ratio too high ({value})"}},
                              adverse_class="denied")
    gen.reason_codes(X_denied)     # list[list[ReasonCode]]
    gen.faithfulness(X_denied, k=3).passed
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._core import build_imputed_frame, resolve_adapter, task_of
from .shapley import Explanation, ICLExplainer

__all__ = ["ReasonCode", "ReasonCodeGenerator", "FaithfulnessResult", "load_mapping"]

logger = logging.getLogger(__name__)

_DEFAULT_TEXT = "{feature} ({value}) is {direction} than typical ({reference})"


@dataclass(frozen=True)
class ReasonCode:
    """One reason for a decision.

    Attributes:
        feature: Feature name.
        value: The row's value of the feature.
        contribution: Shapley contribution towards the adverse outcome
            (positive = pushes towards denial).
        code: Reason code (from the mapping or ``RC<index>``).
        text: Rendered explanation text.
        rank: 1-based rank within the row.
    """

    feature: str
    value: Any
    contribution: float
    code: str
    text: str
    rank: int = 0


@dataclass
class FaithfulnessResult:
    """Deletion test of reason codes.

    Attributes:
        per_row: DataFrame with ``score`` (adverse score of the row),
            ``drop_top_k`` (score drop when the top-k cited features are
            replaced by background values), ``drop_random_k`` (mean drop for
            random k-feature sets) and ``top_features``.
        k: Number of deleted features.
        mean_drop_top_k / mean_drop_random_k: Aggregates over rows.
        win_rate: Fraction of rows with ``drop_top_k > drop_random_k``.
    """

    per_row: pd.DataFrame
    k: int
    mean_drop_top_k: float
    mean_drop_random_k: float
    win_rate: float
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """``True`` when deleting cited features hurts more than deleting random ones."""
        return self.mean_drop_top_k > self.mean_drop_random_k

    def summary(self) -> dict[str, Any]:
        return {"k": self.k, "mean_drop_top_k": self.mean_drop_top_k,
                "mean_drop_random_k": self.mean_drop_random_k, "win_rate": self.win_rate,
                "passed": self.passed}


def load_mapping(mapping: Mapping | str | None) -> dict[str, dict[str, str]]:
    """Normalise a reason mapping.

    Accepts ``None``, a dict ``{feature: "template"}`` or
    ``{feature: {"code": ..., "text": ..., "text_favorable": ...}}``, or the
    path of a YAML file holding such a dict (optionally under a top-level
    ``reasons`` / ``features`` / ``mapping`` key).
    """
    if mapping is None:
        return {}
    if isinstance(mapping, str):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - pyyaml is a core dependency
            raise ImportError("YAML mappings need pyyaml: pip install pyyaml") from exc
        with open(mapping, encoding="utf-8") as fh:
            mapping = yaml.safe_load(fh) or {}
        for key in ("reasons", "features", "mapping", "reason_codes"):
            if isinstance(mapping, dict) and isinstance(mapping.get(key), dict):
                mapping = mapping[key]
                break
    if not isinstance(mapping, Mapping):
        raise TypeError("mapping must be a dict, a YAML path or None")
    out: dict[str, dict[str, str]] = {}
    for feat, spec in mapping.items():
        if isinstance(spec, str):
            out[str(feat)] = {"text": spec}
        elif isinstance(spec, Mapping):
            out[str(feat)] = {str(k): str(v) for k, v in spec.items()}
        else:
            raise TypeError(f"mapping entry for {feat!r} must be a str or dict")
    return out


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.4g}"
    return str(v)


class ReasonCodeGenerator:
    """Ranked adverse-action reason codes with a faithfulness check.

    Args:
        explainer: An :class:`~tabtune.explain.ICLExplainer` (recommended; also
            powers :meth:`faithfulness`) or a precomputed
            :class:`~tabtune.explain.Explanation`.
        mapping: ``{feature: template | {code, text, text_favorable}}`` or a
            YAML path. Templates may use ``{feature}``, ``{value}``,
            ``{raw_value}``, ``{contribution}``, ``{direction}`` (``higher`` /
            ``lower`` / ``different``) and ``{reference}`` (background mean or
            mode).
        top_k: Reasons per row.
        direction: ``'adverse'`` (only features pushing towards the adverse
            outcome, largest first) or ``'both'`` (largest ``|contribution|``).
        adverse_class: The unfavourable class (e.g. ``'denied'``). Default: the
            first class of the model's ``classes_``.
        higher_is_adverse: Regression only - whether a larger prediction is the
            unfavourable direction (default ``False``: low scores are adverse).
        model / background: Used by :meth:`faithfulness` when ``explainer`` is a
            bare ``Explanation``.
        min_contribution: Ignore contributions at or below this value
            (``'adverse'`` mode).
    """

    def __init__(self, explainer: ICLExplainer | Explanation,
                 mapping: Mapping | str | None = None, top_k: int = 4,
                 direction: str = "adverse", adverse_class: Any = None,
                 higher_is_adverse: bool = False, model: Any = None, background: Any = None,
                 min_contribution: float = 0.0) -> None:
        if direction not in ("adverse", "both"):
            raise ValueError("direction must be 'adverse' or 'both'")
        if not isinstance(explainer, (ICLExplainer, Explanation)):
            raise TypeError("explainer must be an ICLExplainer or an Explanation")
        self.explainer = explainer
        self.mapping = load_mapping(mapping)
        self.top_k = max(1, int(top_k))
        self.direction = direction
        self.adverse_class = adverse_class
        self.higher_is_adverse = bool(higher_is_adverse)
        self.model = model
        self.background = background
        self.min_contribution = float(min_contribution)

    # ------------------------------------------------------------------ internals
    @property
    def _adapter(self):
        if isinstance(self.explainer, ICLExplainer):
            return self.explainer.adapter
        if self.model is None:
            return None
        return resolve_adapter(self.model)

    def _explanation(self, X: Any = None) -> Explanation:
        if isinstance(self.explainer, Explanation):
            if X is not None and len(X) != len(self.explainer):
                raise ValueError("a precomputed Explanation only covers its own rows; pass "
                                 "X=None or use an ICLExplainer")
            return self.explainer
        if X is None:
            raise ValueError("X is required when the generator wraps an ICLExplainer")
        return self.explainer.explain(X)

    def _task(self, expl: Explanation) -> str:
        if expl.task_type:
            return expl.task_type
        adapter = self._adapter
        return task_of(adapter) if adapter is not None else "classification"

    def _classes(self, expl: Explanation) -> list[Any]:
        adapter = self._adapter
        if adapter is not None and getattr(adapter, "classes_", None) is not None:
            return list(np.asarray(adapter.classes_).tolist())
        return list(expl.output_names)

    def adverse_label(self, expl: Explanation | None = None) -> Any:
        """The unfavourable class label (classification)."""
        if self.adverse_class is not None:
            return self.adverse_class
        classes = self._classes(expl) if expl is not None else list(
            np.asarray(self._adapter.classes_).tolist())
        return classes[0]

    def adverse_contributions(self, expl: Explanation) -> np.ndarray:
        """``(n, d)`` contributions towards the adverse outcome."""
        if self._task(expl) == "regression":
            phi = expl.values if expl.values.ndim == 2 else expl.values[:, :, 0]
            return phi if self.higher_is_adverse else -phi
        target = str(self.adverse_label(expl))
        names = [str(c) for c in expl.output_names]
        if target in names:
            k = names.index(target)
            return expl.values[:, :, k] if expl.values.ndim == 3 else expl.values
        classes = [str(c) for c in self._classes(expl)]
        if expl.values.ndim == 2 and len(classes) == 2 and target in classes:
            # binary: p_adverse = 1 - p_other, so its attributions are negated
            return -expl.values
        raise ValueError(f"the explanation does not cover the adverse class {target!r}; "
                         "explain all classes (class_index=None)")

    def _reference(self, expl: Explanation) -> pd.Series:
        bg = None
        if isinstance(self.explainer, ICLExplainer):
            try:
                bg = self.explainer.background_frame(list(expl.feature_names))
            except Exception:  # pragma: no cover - context unavailable
                bg = None
        if bg is None and self.background is not None:
            from ..adapters import to_pandas

            bg = to_pandas(self.background)
        if bg is None:
            bg = expl.data
        ref = {}
        for c in expl.feature_names:
            s = bg[c]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                ref[c] = float(s.mean())
            else:
                mode = s.mode()
                ref[c] = mode.iloc[0] if len(mode) else None
        return pd.Series(ref, dtype=object)

    def _render(self, feature: str, j: int, value: Any, contribution: float,
                reference: Any) -> tuple[str, str]:
        spec = self.mapping.get(feature, {})
        code = spec.get("code", f"RC{j + 1:02d}")
        if isinstance(value, (int, float, np.number)) and isinstance(reference, (int, float)):
            direction = "higher" if float(value) > float(reference) else "lower"
        else:
            direction = "different"
        favorable = contribution < 0
        template = (spec.get("text_favorable") if favorable and "text_favorable" in spec
                    else spec.get("text", _DEFAULT_TEXT))
        fields = _SafeDict(feature=feature, value=_fmt(value), raw_value=value,
                           contribution=f"{contribution:+.4g}", direction=direction,
                           reference=_fmt(reference) if reference is not None else "n/a",
                           code=code)
        return code, template.format_map(fields)

    def _top_features(self, contrib: np.ndarray, k: int) -> list[int]:
        if self.direction == "adverse":
            order = np.argsort(-contrib, kind="stable")
            return [int(j) for j in order if contrib[j] > self.min_contribution][:k]
        return [int(j) for j in np.argsort(-np.abs(contrib), kind="stable")[:k]]

    # ------------------------------------------------------------------ public
    def reason_codes(self, X: Any = None) -> list[list[ReasonCode]]:
        """Ranked reason codes for every row of ``X``.

        Returns:
            One list per row with up to ``top_k`` :class:`ReasonCode` objects.
            With ``direction='adverse'`` a row whose features all push towards
            the favourable outcome gets an empty list.
        """
        return self._codes(self._explanation(X))

    def _codes(self, expl: Explanation) -> list[list[ReasonCode]]:
        contrib = self.adverse_contributions(expl)
        ref = self._reference(expl)
        out: list[list[ReasonCode]] = []
        for r in range(len(expl)):
            codes = []
            for rank, j in enumerate(self._top_features(contrib[r], self.top_k), start=1):
                feat = expl.feature_names[j]
                value = expl.data.iloc[r, j]
                c = float(contrib[r, j])
                code, text = self._render(feat, j, value, c, ref.get(feat))
                codes.append(ReasonCode(feature=feat, value=value, contribution=c, code=code,
                                        text=text, rank=rank))
            out.append(codes)
        return out

    def to_frame(self, X: Any = None) -> pd.DataFrame:
        """Reason codes as a long DataFrame (``row, rank, feature, value, contribution,
        code, text``)."""
        expl = self._explanation(X)
        codes = self._codes(expl)
        rows = [{"row": expl.data.index[r], "rank": c.rank, "feature": c.feature,
                 "value": c.value, "contribution": c.contribution, "code": c.code,
                 "text": c.text} for r, lst in enumerate(codes) for c in lst]
        return pd.DataFrame(rows, columns=["row", "rank", "feature", "value", "contribution",
                                           "code", "text"])

    def _adverse_score(self, adapter: Any, Z: pd.DataFrame, task: str,
                       expl: Explanation) -> np.ndarray:
        if task == "regression":
            p = np.asarray(adapter.predict(Z), dtype=float)
            return p if self.higher_is_adverse else -p
        classes = [str(c) for c in np.asarray(adapter.classes_).tolist()]
        k = classes.index(str(self.adverse_label(expl)))
        return np.asarray(adapter.predict_proba(Z), dtype=float)[:, k]

    def faithfulness(self, X: Any = None, k: int | None = None, n_random: int = 20,
                     random_state: int | None = 0, max_background: int = 50
                     ) -> FaithfulnessResult:
        """Deletion test: do the cited features matter more than random ones?

        For each row the top-``k`` cited features are replaced by background
        rows (interventional deletion, averaged over the background) and the
        drop of the adverse score (adverse-class probability, or the oriented
        regression output) is compared with the mean drop over ``n_random``
        random ``k``-feature sets. With ``direction='both'`` absolute score
        changes are compared.

        Returns:
            :class:`FaithfulnessResult` (per-row drops and aggregates).
        """
        from ..adapters import to_pandas

        expl = self._explanation(X)
        adapter = self._adapter
        if adapter is None:
            raise ValueError("faithfulness needs a model: wrap an ICLExplainer or pass model=")
        if isinstance(self.explainer, ICLExplainer):
            bg = self.explainer.background_frame(list(expl.feature_names))
        elif self.background is not None:
            bg = to_pandas(self.background)[list(expl.feature_names)]
        else:
            raise ValueError("faithfulness needs background rows: pass background=")
        rng = np.random.default_rng(random_state)
        if len(bg) > max_background:
            bg = bg.iloc[np.sort(rng.choice(len(bg), max_background, replace=False))]
        task = self._task(expl)
        d = len(expl.feature_names)
        k = self.top_k if k is None else int(k)
        k = max(1, min(k, d))
        contrib = self.adverse_contributions(expl)
        base_scores = self._adverse_score(adapter, expl.data, task, expl)
        rows = []
        for r in range(len(expl)):
            top = self._top_features(contrib[r], k)
            if not top:  # nothing adverse to delete
                top = [int(j) for j in np.argsort(-contrib[r], kind="stable")[:k]]
            masks = np.ones((1 + n_random, d), dtype=bool)
            masks[0, top] = False
            for t in range(n_random):
                masks[1 + t, rng.choice(d, size=len(top), replace=False)] = False
            Z = build_imputed_frame(expl.data.iloc[[r]], bg, masks)
            s = self._adverse_score(adapter, Z, task, expl).reshape(1 + n_random, len(bg))
            s = s.mean(axis=1)
            drops = base_scores[r] - s
            if self.direction == "both":
                drops = np.abs(drops)
            rows.append({"score": float(base_scores[r]), "drop_top_k": float(drops[0]),
                         "drop_random_k": float(drops[1:].mean()),
                         "top_features": ",".join(expl.feature_names[j] for j in top)})
        per_row = pd.DataFrame(rows, index=expl.data.index)
        res = FaithfulnessResult(
            per_row=per_row, k=k, mean_drop_top_k=float(per_row.drop_top_k.mean()),
            mean_drop_random_k=float(per_row.drop_random_k.mean()),
            win_rate=float((per_row.drop_top_k > per_row.drop_random_k).mean()),
            extra={"n_random": n_random, "n_background": len(bg)})
        logger.debug("[Explain] reason-code faithfulness: %s", res.summary())
        return res
