"""Sparse counterfactual explanations ("what would have to change?").

:class:`CounterfactualSearch` finds nearby rows that receive a desired
prediction, changing at most ``max_changes`` mutable features:

1. **Greedy categorical moves** - every single change of a mutable
   categorical feature to an observed level is tried first.
2. **Growing spheres** (Laugel et al., 2018, Alg. 1-2) for numeric features:
   candidates are drawn uniformly in spherical layers ``a <= ||z - x|| < b``
   (in robust-scaled units, over a random subset of ``<= max_changes``
   features) with the radius first shrunk until no enemy is found, then grown
   layer by layer until valid counterfactuals appear.
3. **Sparsification** (Laugel et al., 2018, Alg. 3): changed features are
   reverted, smallest change first, while the prediction stays valid, then a
   line search pulls the remaining changes towards ``x``.

Distances are L1 in units of the median absolute deviation (Wachter et al.,
2017, Eq. (5)) plus 1 per changed categorical feature.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._core import ensure_fitted, resolve_adapter, task_of

__all__ = ["CounterfactualSearch"]

logger = logging.getLogger(__name__)


def _is_categorical(s: pd.Series) -> bool:
    return (isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object
            or pd.api.types.is_bool_dtype(s) or pd.api.types.is_string_dtype(s))


class CounterfactualSearch:
    """Growing-spheres + greedy counterfactual search for any adapter.

    Args:
        model: Fitted model (anything ``as_adapter`` accepts). Pass
            ``y_reference`` to fit an unfitted one on ``X_reference``.
        X_reference: Reference rows defining feature scales, bounds and
            categorical levels.
        immutable: Features that must never change (e.g. age, protected
            attributes).
        bounds: ``{feature: (low, high)}`` for numeric features; defaults to
            the reference min / max.
        categorical: Categorical feature names; default: object / category /
            bool columns.
        random_state: Seed.
        y_reference: Labels for fitting an unfitted model.
    """

    def __init__(self, model: Any, X_reference: Any, immutable: Sequence[str] = (),
                 bounds: Mapping[str, tuple[float, float]] | None = None,
                 categorical: Sequence[str] | None = None, random_state: int | None = 0,
                 y_reference: Any = None) -> None:
        from ..adapters import to_pandas, to_series

        self.X_reference = to_pandas(X_reference)
        if len(self.X_reference) == 0:
            raise ValueError("X_reference must not be empty")
        self.adapter = resolve_adapter(model)
        ensure_fitted(self.adapter, self.X_reference,
                      to_series(y_reference) if y_reference is not None else None,
                      component="Explain")
        self.task = task_of(self.adapter)
        cols = list(self.X_reference.columns)
        unknown = [c for c in immutable if c not in cols]
        if unknown:
            raise KeyError(f"immutable features {unknown} not in X_reference")
        self.immutable = set(immutable)
        if categorical is None:
            categorical = [c for c in cols if _is_categorical(self.X_reference[c])]
        self.categorical = [c for c in cols if c in set(categorical)]
        self.numeric = [c for c in cols if c not in set(self.categorical)]
        self.random_state = random_state
        ref_num = self.X_reference[self.numeric].astype(float)
        med = ref_num.median()
        mad = (ref_num - med).abs().median() * 1.4826
        std = ref_num.std(ddof=0)
        scale = mad.where(mad > 1e-12, std).where(lambda s: s > 1e-12, 1.0)
        self.scale = scale.to_numpy(dtype=float)
        bounds = dict(bounds or {})
        lo_ref, hi_ref = ref_num.min(), ref_num.max()

        def _bound(c: str, k: int, default: float) -> float:
            b = bounds.get(c)
            return float(b[k]) if b is not None and b[k] is not None else float(default)

        self.low = np.array([_bound(c, 0, lo_ref[c]) for c in self.numeric], dtype=float)
        self.high = np.array([_bound(c, 1, hi_ref[c]) for c in self.numeric], dtype=float)
        self.integer = np.array([pd.api.types.is_integer_dtype(self.X_reference[c])
                                 for c in self.numeric], dtype=bool)
        self.levels = {c: self.X_reference[c].value_counts().index.tolist()
                       for c in self.categorical}
        self.mutable_num = np.array([c not in self.immutable for c in self.numeric], dtype=bool)
        self.mutable_cat = [c for c in self.categorical if c not in self.immutable]

    # ------------------------------------------------------------------ target
    def _outputs(self, Z: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (prediction, score) where larger score means closer to valid."""
        if self.task == "classification":
            proba = np.asarray(self.adapter.predict_proba(Z), dtype=float)
            classes = np.asarray(self.adapter.classes_)
            pred = classes[np.argmax(proba, axis=1)]
            if self._desired_pos is not None:
                score = proba[:, self._desired_pos]
            else:
                score = 1.0 - proba[:, self._orig_pos]
            return pred, score
        pred = np.asarray(self.adapter.predict(Z), dtype=float)
        lo, hi = self._range
        score = -np.maximum(lo - pred, 0.0) - np.maximum(pred - hi, 0.0)
        return pred, score

    def _valid(self, pred: np.ndarray) -> np.ndarray:
        if self.task == "classification":
            labels = np.asarray([str(p) for p in pred])
            if self._desired is not None:
                return labels == str(self._desired)
            return labels != str(self._orig_label)
        lo, hi = self._range
        return (pred >= lo) & (pred <= hi)

    # ------------------------------------------------------------------ helpers
    def _frame(self, x: pd.DataFrame, num: np.ndarray, cat: dict[str, np.ndarray]
               ) -> pd.DataFrame:
        Z = pd.concat([x] * len(num), ignore_index=True)
        for j, c in enumerate(self.numeric):
            vals = num[:, j]
            Z[c] = vals.round().astype(Z[c].dtype) if self.integer[j] else vals.astype(float)
        for c, vals in cat.items():
            Z[c] = pd.Series(vals).astype(x[c].dtype).to_numpy() if len(vals) else Z[c]
        return Z

    def _clip(self, num: np.ndarray, x_num: np.ndarray) -> np.ndarray:
        """Clip / round only the entries that differ from ``x`` (bounds apply to changes)."""
        changed = num != x_num[None, :]
        fixed = np.clip(num, self.low, self.high)
        fixed[:, self.integer] = np.round(fixed[:, self.integer])
        return np.where(changed, fixed, x_num[None, :])

    def _distance(self, x_num: np.ndarray, num: np.ndarray, n_cat_changes: np.ndarray
                  ) -> np.ndarray:
        return np.abs((num - x_num) / self.scale).sum(axis=1) + n_cat_changes

    def _sample_layer(self, x_num: np.ndarray, a: float, b: float, size: int,
                      max_changes: int, rng: np.random.Generator) -> np.ndarray:
        """Uniform samples in the layer a <= ||(z-x)/scale||_2 < b over sparse subsets."""
        mutable = np.flatnonzero(self.mutable_num)
        num = np.repeat(x_num[None, :], size, axis=0)
        if len(mutable) == 0:
            return num
        kmax = max(1, min(max_changes, len(mutable)))
        for i in range(size):
            k = int(rng.integers(1, kmax + 1))
            feats = rng.choice(mutable, size=k, replace=False)
            u = rng.normal(size=k)
            u /= max(np.linalg.norm(u), 1e-12)
            rad = (rng.uniform() * (b ** k - a ** k) + a ** k) ** (1.0 / k)
            num[i, feats] += rad * u * self.scale[feats]
        return self._clip(num, x_num)

    # ------------------------------------------------------------------ search
    def find(self, x: Any, desired_class: Any = None,
             target_range: tuple[float, float] | None = None, max_changes: int = 3,
             n_samples: int = 2000, n_counterfactuals: int = 5) -> pd.DataFrame:
        """Search counterfactuals for a single row ``x``.

        Args:
            x: One row (DataFrame with one row, Series or 1-D array).
            desired_class: Target class (classification). ``None``: any class
                other than the current prediction.
            target_range: ``(low, high)`` target interval (regression).
            max_changes: Maximum number of changed features.
            n_samples: Total sampling budget for growing spheres.
            n_counterfactuals: Rows to return.

        Returns:
            DataFrame with the feature columns plus ``n_changes``, ``distance``,
            ``prediction``, ``score`` (desired-class probability, or negative
            distance to the target range), ``valid`` and ``changed_features``.
            Valid rows come first; among them the closest candidate of every
            distinct set of changed features is listed first (sorted by
            sparsity, then distance), followed by the remaining candidates in
            the same order, so the top rows are diverse. Without any valid
            counterfactual the closest attempts are returned with
            ``valid=False``.
        """
        from ..adapters import to_pandas

        if isinstance(x, pd.Series):
            x = x.to_frame().T
        x = to_pandas(x, list(self.X_reference.columns))
        if len(x) != 1:
            raise ValueError("find() explains exactly one row")
        x = x[list(self.X_reference.columns)].reset_index(drop=True)
        x = x.astype(self.X_reference.dtypes.to_dict(), errors="ignore")
        rng = np.random.default_rng(self.random_state)
        max_changes = max(1, int(max_changes))

        # ---- target definition
        self._desired = self._desired_pos = self._orig_label = self._orig_pos = None
        self._range = (-np.inf, np.inf)
        if self.task == "classification":
            classes = list(np.asarray(self.adapter.classes_).tolist())
            proba = np.asarray(self.adapter.predict_proba(x), dtype=float)[0]
            self._orig_pos = int(np.argmax(proba))
            self._orig_label = classes[self._orig_pos]
            if desired_class is not None:
                str_classes = [str(c) for c in classes]
                if str(desired_class) not in str_classes:
                    raise ValueError(f"desired_class {desired_class!r} not in {classes}")
                self._desired_pos = str_classes.index(str(desired_class))
                self._desired = classes[self._desired_pos]
        else:
            if target_range is None:
                raise ValueError("regression counterfactuals need target_range=(low, high)")
            self._range = (float(target_range[0]), float(target_range[1]))

        x_num = x[self.numeric].to_numpy(dtype=float)[0] if self.numeric else np.zeros(0)
        x_cat = {c: x[c].iloc[0] for c in self.categorical}
        cand_num: list[np.ndarray] = []
        cand_cat: list[dict[str, Any]] = []

        # ---- 1. greedy single categorical changes
        cat_moves = [(c, lev) for c in self.mutable_cat for lev in self.levels[c]
                     if str(lev) != str(x_cat[c])]
        if cat_moves:
            num = np.repeat(x_num[None, :], len(cat_moves), axis=0)
            cats = {c: np.array([x_cat[c]] * len(cat_moves), dtype=object)
                    for c in self.mutable_cat}
            for i, (c, lev) in enumerate(cat_moves):
                cats[c][i] = lev
            Z = self._frame(x, num, cats)
            pred, _ = self._outputs(Z)
            for i in np.flatnonzero(self._valid(pred)):
                cand_num.append(num[i])
                cand_cat.append({c: cats[c][i] for c in self.mutable_cat})

        # ---- 2. growing spheres over numeric features (+ random categorical moves)
        if self.mutable_num.any():
            n_layers = 12
            batch = max(50, int(n_samples) // (n_layers + 4))
            spent = 0
            radius = 1.0
            # shrink until the sphere holds no enemy (Laugel et al., 2018, Alg. 1)
            for _ in range(4):
                num = self._sample_layer(x_num, 0.0, radius, batch, max_changes, rng)
                spent += batch
                pred, _ = self._outputs(self._frame(x, num, {}))
                if not self._valid(pred).any():
                    break
                radius /= 2.0
            a, step = 0.0, radius
            found = 0
            while spent < n_samples and found < 4 * n_counterfactuals:
                b = a + step
                num = self._sample_layer(x_num, a, b, batch, max_changes, rng)
                cats: dict[str, np.ndarray] = {}
                if self.mutable_cat:
                    # with probability 0.25 also move one categorical feature
                    cats = {c: np.array([x_cat[c]] * batch, dtype=object)
                            for c in self.mutable_cat}
                    flip = rng.uniform(size=batch) < 0.25
                    for i in np.flatnonzero(flip):
                        c = self.mutable_cat[int(rng.integers(len(self.mutable_cat)))]
                        cats[c][i] = self.levels[c][int(rng.integers(len(self.levels[c])))]
                spent += batch
                pred, _ = self._outputs(self._frame(x, num, cats))
                ok = np.flatnonzero(self._valid(pred))
                for i in ok:
                    cand_num.append(num[i])
                    cand_cat.append({c: cats[c][i] for c in cats})
                found += len(ok)
                a = b
                if a > 10.0 * np.sqrt(max(1, len(self.numeric))):
                    break

        if not cand_num:
            return self._fallback(x, x_num, x_cat, max_changes, n_samples, n_counterfactuals,
                                  rng)

        # ---- 3. sparsify the closest candidates
        cand = np.asarray(cand_num)
        n_cat = np.array([sum(str(cc.get(c, x_cat[c])) != str(x_cat[c]) for c in cc)
                          for cc in cand_cat], dtype=float)
        dist = self._distance(x_num, cand, n_cat)
        order = np.argsort(dist)[:max(4 * n_counterfactuals, 10)]
        results = []
        for i in order:
            num_i, cat_i = self._sparsify(x, x_num, x_cat, cand[i].copy(), dict(cand_cat[i]),
                                          max_changes)
            results.append(self._record(x, x_num, x_cat, num_i, cat_i))
        df = pd.DataFrame(results)
        df = df[df["n_changes"] <= max_changes] if (df["n_changes"] <= max_changes).any() else df
        df = df.drop_duplicates(subset=list(self.X_reference.columns))
        df = df.sort_values(["valid", "n_changes", "distance"], ascending=[False, True, True])
        # diversity: the best candidate of every distinct set of changed features first
        first = ~df.duplicated(subset=["valid", "changed_features"])
        df = pd.concat([df[first], df[~first]])
        df = df.sort_values(["valid"], ascending=False, kind="stable")
        logger.debug("[Explain] counterfactual search: %d valid candidates", int(df.valid.sum()))
        return df.head(n_counterfactuals).reset_index(drop=True)

    def _evaluate_one(self, x, num: np.ndarray, cat: dict[str, Any]) -> tuple[Any, float, bool]:
        Z = self._frame(x, num[None, :], {c: np.array([v], dtype=object) for c, v in cat.items()})
        pred, score = self._outputs(Z)
        return pred[0], float(score[0]), bool(self._valid(pred)[0])

    def _sparsify(self, x, x_num, x_cat, num, cat, max_changes):
        """Revert changes (smallest first) while valid; then line-search towards x."""
        while True:
            changed = [(abs(num[j] - x_num[j]) / self.scale[j], "num", j)
                       for j in range(len(x_num)) if num[j] != x_num[j]]
            changed += [(1.0, "cat", c) for c, v in cat.items() if str(v) != str(x_cat[c])]
            changed.sort(key=lambda t: t[0])
            improved = False
            for _, kind, key in changed:
                n2, c2 = num.copy(), dict(cat)
                if kind == "num":
                    n2[key] = x_num[key]
                else:
                    c2[key] = x_cat[key]
                if self._evaluate_one(x, n2, c2)[2]:
                    num, cat, improved = n2, c2, True
                    break
            if not improved:
                break
        # line search on the remaining numeric change: smallest t in (0, 1] still valid
        diff = num - x_num
        if np.any(diff != 0):
            ts = np.linspace(0.05, 1.0, 20)
            grid = self._clip(x_num[None, :] + ts[:, None] * diff[None, :], x_num)
            cats = {c: np.array([v] * len(ts), dtype=object) for c, v in cat.items()}
            pred, _ = self._outputs(self._frame(x, grid, cats))
            ok = np.flatnonzero(self._valid(pred))
            if len(ok):
                num = grid[ok[0]]
        return num, cat

    def _record(self, x, x_num, x_cat, num, cat) -> dict[str, Any]:
        pred, score, valid = self._evaluate_one(x, num, cat)
        row = {c: x[c].iloc[0] for c in self.X_reference.columns}
        changed = []
        for j, c in enumerate(self.numeric):
            v = int(round(num[j])) if self.integer[j] else float(num[j])
            row[c] = v
            if num[j] != x_num[j]:
                changed.append(c)
        for c, v in cat.items():
            row[c] = v
            if str(v) != str(x_cat[c]):
                changed.append(c)
        n_cat = sum(1 for c in cat if str(cat[c]) != str(x_cat[c]))
        row.update({
            "n_changes": len(changed),
            "distance": float(self._distance(x_num, num[None, :], np.array([n_cat]))[0]),
            "prediction": pred,
            "score": score,
            "valid": valid,
            "changed_features": ",".join(changed),
        })
        return row

    def _fallback(self, x, x_num, x_cat, max_changes, n_samples, n_counterfactuals, rng):
        """No valid candidate: return the highest-scoring attempts (valid=False)."""
        logger.info("[Explain] no valid counterfactual found within the budget")
        num = self._sample_layer(x_num, 0.0, 3.0, max(50, n_samples // 4), max_changes, rng)
        _, score = self._outputs(self._frame(x, num, {}))
        best = np.argsort(-score)[:n_counterfactuals]
        rows = [self._record(x, x_num, x_cat, num[i], {}) for i in best]
        return pd.DataFrame(rows).reset_index(drop=True)
