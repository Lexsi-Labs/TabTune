"""Causilo 1.5 preprocessor for TabTune's DataProcessor.

Causilo 1.5 encodes string, boolean and categorical columns, keeps missing
values and fits its feature views (standardisation, robust scaling,
Rank-Gaussian, tail compression) inside ``fit``, so features pass through
untouched. Classification targets are label-encoded so ``classes_`` is
contiguous; regression targets pass through (Causilo standardises them itself).
"""

from .tabldm_preprocessor import TabLDMPreprocessor


class Causilo15Preprocessor(TabLDMPreprocessor):
    pass
