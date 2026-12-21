# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# TabTune vendoring note: upstream's ``Translator`` and ``BedrockTranslator`` (free text -> statements
# through an LLM on AWS Bedrock) are not vendored, nor is anything only they use (``translation.py``,
# ``_prompt.py``, ``_reply.py``, ``bedrock.py``, ``prompts/``). The statement types of ``translation.py``
# live in ``statements.py``. The docstring and exports below changed accordingly.

"""Text conditioning for Chronos-3: a ``ForecastTexts`` holds the statements written for a forecast, which
``Chronos3Pipeline.predict_df`` lays out per series and embeds with ``Chronos3TextEncoder`` into
``Chronos3TextInputs``, what ``Chronos3Model`` takes."""

from .encoding import Chronos3TextEncoder, Chronos3TextInputs
from .statements import ForecastTexts, ItemTranslation, Statement, StatementType

__all__ = [
    "Chronos3TextEncoder",
    "Chronos3TextInputs",
    "ForecastTexts",
    "ItemTranslation",
    "Statement",
    "StatementType",
]
