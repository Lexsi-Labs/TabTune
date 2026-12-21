"""FirePFN preprocessor for TabTune's DataProcessor.

FirePFN ordinal-encodes string and categorical columns inside ``fit`` and runs
its own feature selection, normalisation and outlier clipping, so features pass
through untouched.
"""

from .tabldm_preprocessor import TabLDMPreprocessor


class FirePFNPreprocessor(TabLDMPreprocessor):
    pass
