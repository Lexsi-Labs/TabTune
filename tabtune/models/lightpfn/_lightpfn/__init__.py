"""LightPFN: compact tabular inference, pretrained only on synthetic data.

Vendored into TabTune from LightPFN 2.0.2; see ../PROVENANCE.md. ``warmup`` (Triton pre-compilation) is not vendored.
"""

__version__ = "2.0.2"
__all__ = ["Config", "LightPFN", "LightPFNClassifier", "LightPFNRegressor", "load_model", "load_pretrained", "save_model", "__version__"]


def __getattr__(name):
    if name in ("Config", "LightPFN"):
        from .model import lightpfn
        value = getattr(lightpfn, name)
    elif name == "LightPFNClassifier":
        try:
            from .sklearn import LightPFNClassifier
        except ModuleNotFoundError as exc:
            if exc.name != "sklearn":
                raise
            raise ImportError("LightPFNClassifier requires scikit-learn: `pip install scikit-learn`.") from exc
        value = LightPFNClassifier
    elif name == "LightPFNRegressor":
        from .regressor import LightPFNRegressor
        value = LightPFNRegressor
    elif name in ("load_model", "load_pretrained", "save_model"):
        from . import checkpoint
        value = getattr(checkpoint, name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
