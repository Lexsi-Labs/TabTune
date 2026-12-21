"""Inpriora preprocessor for TabTune's DataProcessor.

Inpriora encodes string, categorical and boolean columns inside ``fit``
(ordinal codes with missing values kept as NaN), computes its per-cell rank
channel and builds its own normalised, feature-permuted ensemble views, so
features pass through untouched. Regression targets pass through as floats:
the estimator standardises them and applies its own per-member target
transforms.
"""

from .tabldm_preprocessor import TabLDMPreprocessor


class InprioraPreprocessor(TabLDMPreprocessor):
    pass
