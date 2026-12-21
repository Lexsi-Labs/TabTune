"""Input normalisation: numpy, pandas, polars, pyarrow → pandas."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = ["to_pandas", "to_series", "column_names"]


def _from_arrow_like(X):
    try:
        import pyarrow as pa
    except ImportError:  # pragma: no cover - pyarrow is a core dependency
        return None
    if isinstance(X, (pa.Table, pa.RecordBatch)):
        return X.to_pandas()
    if hasattr(X, "__arrow_c_stream__"):
        try:
            return pa.table(X).to_pandas()
        except Exception:
            return None
    return None


def to_pandas(X, feature_names: Sequence[str] | None = None) -> pd.DataFrame:
    """Convert any supported tabular container to a pandas DataFrame.

    Supported: ``pd.DataFrame``, ``np.ndarray`` / lists (columns named
    ``x0..x{d-1}`` unless ``feature_names`` is given), polars DataFrames,
    pyarrow Tables and any object exposing ``__arrow_c_stream__`` or
    ``to_pandas()``.
    """
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, pd.Series):
        return X.to_frame()
    mod = type(X).__module__
    if mod.startswith("polars"):
        try:
            return X.to_pandas()
        except Exception:
            return pd.DataFrame({c: X[c].to_list() for c in X.columns})
    arrow = _from_arrow_like(X)
    if arrow is not None:
        return arrow
    if hasattr(X, "to_pandas") and not isinstance(X, np.ndarray):
        return X.to_pandas()
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    cols = list(feature_names) if feature_names is not None else [f"x{i}" for i in range(arr.shape[1])]
    if len(cols) != arr.shape[1]:
        cols = [f"x{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


def to_series(y, name: str | None = None) -> pd.Series:
    """Convert a target vector (numpy, list, polars Series, pandas) to a Series."""
    if isinstance(y, pd.Series):
        return y
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("y must be one-dimensional")
        return y.iloc[:, 0]
    if type(y).__module__.startswith("polars"):
        return pd.Series(y.to_list(), name=name or getattr(y, "name", None))
    arr = np.asarray(y)
    if arr.ndim > 1:
        arr = arr.ravel()
    return pd.Series(arr, name=name)


def column_names(X) -> list[str] | None:
    """Return string column names of ``X`` or ``None`` if it has none."""
    cols = getattr(X, "columns", None)
    if cols is None:
        return None
    names = [str(c) for c in cols]
    return names
