"""Tests for ``tabtune tabular`` (tabtune.commands.tabular) and the top-level CLI."""

from __future__ import annotations

import json
import sys

import pandas as pd
import pytest
from _helpers import make_clf

pytestmark = pytest.mark.cli


@pytest.fixture
def csv(tmp_path):
    X, y = make_clf(n=150)
    path = tmp_path / "train.csv"
    X.assign(y=y).to_csv(path, index=False)
    return str(path)


def _run(argv, capsys):
    from tabtune.commands.tabular import main

    code = main(argv)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_list_models_json_and_commercial(capsys):
    code, out, _ = _run(["list-models", "--json"], capsys)
    assert code == 0
    rows = json.loads(out)
    names = {r["Model"] for r in rows}
    assert {"XRFM", "TabICLv2"} <= names
    code, out, _ = _run(["list-models", "--commercial", "--json", "--task", "regression"], capsys)
    rows = json.loads(out)
    assert rows and all(r["Commercial"].startswith("yes") for r in rows)
    code, out, _ = _run(["list-models", "--family", "pfn"], capsys)
    assert code == 0 and "TabPFN" in out and "XRFM" not in out


def test_info_and_doctor(capsys):
    code, out, _ = _run(["info", "xrfm"], capsys)
    assert code == 0 and json.loads(out)["name"] == "XRFM"
    code, _, err = _run(["info", "nope"], capsys)
    assert code == 2 and "Unknown model" in err
    code, out, _ = _run(["doctor", "--json"], capsys)
    report = json.loads(out)
    assert code == 0 and "torch" in report and "extras" in report


def test_top_level_cli_dispatch(capsys):
    from tabtune.cli import main

    assert main(["tabular", "list-models"]) == 0
    assert "XRFM" in capsys.readouterr().out
    assert main(["--help"]) == 0
    help_text = capsys.readouterr().out
    assert "tabular" in help_text and "timeseries" in help_text
    assert main(["timeseries", "list-models", "--json"]) == 0  # existing group still works
    assert json.loads(capsys.readouterr().out)
    assert main(["bogus"]) == 2


def test_entry_point_plugins_are_visible_to_the_cli(capsys, monkeypatch):
    from tabtune.adapters import plugins
    from tabtune.registry import registry as reg
    from tabtune.registry.spec import ModelSpec

    saved = dict(plugins._PLUGINS), plugins._LOADED
    saved_reg = {k: dict(v) for k, v in vars(reg).items()
                 if isinstance(v, dict) and (k.startswith("_") or k == "MODEL_REGISTRY")}

    class EntryPoint:
        name = "cli-plugin"

        @staticmethod
        def load():
            return plugins.PluginSpec(ModelSpec(name="CliPluginModel", family="toy"),
                                      adapter="tabtune.adapters:EstimatorAdapter")

    monkeypatch.setattr(plugins, "_entry_points", lambda: [EntryPoint()])
    plugins._LOADED = False
    try:
        code, out, _ = _run(["info", "CliPluginModel"], capsys)
        assert code == 0 and json.loads(out)["name"] == "CliPluginModel"
    finally:
        plugins._PLUGINS.clear()
        plugins._PLUGINS.update(saved[0])
        plugins._LOADED = saved[1]
        for k, v in saved_reg.items():
            d = getattr(reg, k)
            d.clear()
            d.update(v)


def test_fit_commercial_guardrail_and_unknown_model(csv, capsys):
    from tabtune.registry import list_models

    blocked = next(s.name for s in list_models(task="classification")
                   if s.license.commercial_use_ok is False)
    code, _, err = _run(["fit", "--data", csv, "--target", "y", "--model", blocked,
                         "--commercial"], capsys)
    assert code == 2 and "commercial" in err.lower()
    code, _, err = _run(["fit", "--data", csv, "--target", "y", "--model", "nope"], capsys)
    assert code == 2
    with pytest.raises(SystemExit, match="no target column"):
        _run(["fit", "--data", csv, "--target", "missing", "--model", "XRFM"], capsys)


@pytest.mark.integration
def test_fit_predict_explain_end_to_end(csv, tmp_path, capsys, monkeypatch):
    model_path = str(tmp_path / "model.joblib")
    code, out, _ = _run(["fit", "--data", csv, "--target", "y", "--model", "XRFM",
                         "--out", model_path, "--json", "--model-params",
                         '{"random_state": 0}'], capsys)
    assert code == 0
    res = json.loads(out)
    assert res["model"] == "XRFM" and res["task"] == "classification"
    assert res["metrics"]["accuracy"] > 0.6 and res["saved_to"] == model_path

    pred_path = str(tmp_path / "pred.csv")
    code, _, _ = _run(["predict", "--model", model_path, "--data", csv, "--output", pred_path],
                      capsys)
    pred = pd.read_csv(pred_path)
    assert code == 0 and len(pred) == 150 and set(pred["prediction"]) <= {0, 1, 2}
    code, out, _ = _run(["predict", "--model", model_path, "--data", csv, "--proba"], capsys)
    proba = pd.read_csv(pd.io.common.StringIO(out))
    assert list(proba.columns) == ["proba_0", "proba_1", "proba_2"] and len(proba) == 150

    # A .parquet output is Parquet (not CSV with a parquet name), and --keep copies id columns.
    pytest.importorskip("pyarrow")
    pq_path = str(tmp_path / "pred.parquet")
    code, _, _ = _run(["predict", "--model", model_path, "--data", csv, "--output", pq_path,
                       "--keep", "f0"], capsys)
    pq = pd.read_parquet(pq_path)
    assert code == 0 and list(pq.columns) == ["f0", "prediction"] and len(pq) == 150
    assert pq["f0"].tolist() == pd.read_csv(csv)["f0"].tolist()

    import tabtune.explain

    def unavailable(*a, **k):
        raise RuntimeError("explainer unavailable")

    monkeypatch.setattr(tabtune.explain, "ICLExplainer", unavailable, raising=False)
    code, out, _ = _run(["explain", "--model", model_path, "--data", csv, "--rows", "2",
                         "--json"], capsys)
    exp = json.loads(out)
    assert code == 0 and len(exp["top_features"]) == 2 and exp["method"].startswith("occlusion")


@pytest.mark.integration
def test_leaderboard_cli_skips_non_commercial(csv, capsys):
    code, out, err = _run(["leaderboard", "--data", csv, "--target", "y", "--models",
                           "XRFM,TabPFNv26", "--commercial", "--json"], capsys)
    assert code == 0
    res = json.loads(out)
    assert [r["model"] for r in res["rows"]] == ["XRFM"]
    assert res["skipped"][0]["model"] == "TabPFNv26"
    code, out, err = _run(["leaderboard", "--data", csv, "--target", "y", "--models", "XRFM"],
                          capsys)
    assert code == 0 and "XRFM" in out and "roc_auc_score" in out
