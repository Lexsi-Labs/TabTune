"""LightPFN preprocessor for TabTune's DataProcessor.

LightPFN encodes pandas category, string, object and boolean columns inside
``fit`` (ordinal codes with the fit-time levels, unseen levels and infinite
values as missing), detects integer-coded categoricals, handles missing values
natively, screens columns and builds its own robust feature views per ensemble
member, so features pass through untouched.
"""

from .tabldm_preprocessor import TabLDMPreprocessor


class LightPFNPreprocessor(TabLDMPreprocessor):
    pass
