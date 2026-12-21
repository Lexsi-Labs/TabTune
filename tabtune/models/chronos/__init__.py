"""Chronos (Amazon) vendored for TabTune: v1 (T5), Bolt, Chronos-2 and Chronos-3.

Vendored from amazon-science/chronos-forecasting rather than installed as the
``chronos-forecasting`` pip package, the same way TabTune ships TabFM and
TabPFN v3. Every code path needs only torch, transformers, einops, numpy and
pandas, all core TabTune dependencies.

Provenance (``ATTRIBUTION.md`` used to hold this; the constants below keep it
in code):

* ``chronos.py`` (v1) is upstream apart from two documented import fixes noted
  in its header: upstream imports itself as a top-level ``chronos`` package,
  which does not exist here.
* ``chronos_bolt.py``, ``base.py`` and ``utils.py`` are verbatim; so is
  ``df_utils.py`` apart from ``get_series_lengths``, backported from v3.0.0 for
  Chronos-3. Bolt needed no edits: it only imports ``.base``.
* ``chronos2/`` (Chronos-2) is vendored with import rewrites only, noted in each
  edited file's header: upstream imports itself as a top-level ``chronos``
  package. ``chronos2/trainer.py`` is fine-tuning only and is not vendored, so
  ``Chronos2Pipeline.fit`` is unavailable. ``chronos2/preprocess.py`` also
  carries ``prepare_inputs``, backported from v3.0.0 for Chronos-3 and unused
  by Chronos-2.
* ``chronos3/`` (Chronos-3, text stack included) is vendored from v3.0.0
  (:data:`CHRONOS3_UPSTREAM_VERSION`) onto the v2.3.2 modules above, with import
  rewrites only, plus one compatibility edit: upstream requires transformers>=5,
  so under transformers<5 ``chronos3/model.py`` takes its ``init`` functions from
  ``chronos3/_compat.py``. Only ``chronos3/`` moved to v3.0.0 because v3.0.0's
  ``chronos2/`` dropped the transformers<5 fallbacks. Upstream's LLM
  translator (``Translator``, ``BedrockTranslator`` and the prompts they send)
  is not vendored: text steering reads statements the caller writes
  (``chronos3/text/statements.py``), see ``chronos3/PROVENANCE.md``.
* ``boto_utils.py`` (S3 loading) is not vendored.

Nothing here is imported by ``import tabtune``: the adapters in
``tabtune.models.TimeSeries.chronos``, ``...chronos_bolt``, ``...chronos2`` and
``...chronos3`` load this package when a ``TimeSeriesPipeline`` is fitted.
"""

from .chronos import ChronosConfig, ChronosModel, ChronosPipeline, MeanScaleUniformBins
from .chronos2 import Chronos2ForecastingConfig, Chronos2Model, Chronos2Pipeline
from .chronos3 import Chronos3Config, Chronos3Model, Chronos3Pipeline
from .chronos_bolt import (
    ChronosBoltConfig,
    ChronosBoltModelForForecasting,
    ChronosBoltPipeline,
)

UPSTREAM_VERSION = "2.3.2"
UPSTREAM_COMMIT = "0aba28e9360b6355d5a919596c90b16c25939f02"
UPSTREAM_URL = "https://github.com/amazon-science/chronos-forecasting"
#: ``chronos3/`` alone is vendored from this later release.
CHRONOS3_UPSTREAM_VERSION = "3.0.0"
CHRONOS3_UPSTREAM_COMMIT = "e92ce1f306e69c4a2f734057178dc33b7d11e218"

__all__ = [
    "ChronosConfig",
    "ChronosModel",
    "ChronosPipeline",
    "MeanScaleUniformBins",
    "ChronosBoltConfig",
    "ChronosBoltModelForForecasting",
    "ChronosBoltPipeline",
    "Chronos2ForecastingConfig",
    "Chronos2Model",
    "Chronos2Pipeline",
    "Chronos3Config",
    "Chronos3Model",
    "Chronos3Pipeline",
    "UPSTREAM_VERSION",
    "UPSTREAM_COMMIT",
    "UPSTREAM_URL",
    "CHRONOS3_UPSTREAM_VERSION",
    "CHRONOS3_UPSTREAM_COMMIT",
]
