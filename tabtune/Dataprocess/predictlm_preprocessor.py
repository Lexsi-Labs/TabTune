"""PredictLM preprocessor for TabTune's DataProcessor.

PredictLM standardises every feature with the context statistics inside fit,
and the TabTune estimator ordinal-encodes non-numeric columns and fills missing
cells itself, so features pass through untouched. Regression targets pass
through as floats: the model standardises them per context and predicts in the
original space.
"""

from .tabldm_preprocessor import TabLDMPreprocessor


class PredictLMPreprocessor(TabLDMPreprocessor):
    pass
