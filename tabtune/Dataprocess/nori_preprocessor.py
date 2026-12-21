"""Nori preprocessor for TabTune's DataProcessor.

Nori encodes string and categorical DataFrame columns itself (its fitted
``DataFramePreprocessor``), keeps missing values as NaN for its learned mask
embeddings and builds per-member feature transforms inside the predictor, so
features pass through untouched. Regression targets pass through as floats:
Nori standardises them itself and predicts in the original space.
"""

from .tabldm_preprocessor import TabLDMPreprocessor


class NoriPreprocessor(TabLDMPreprocessor):
    pass
