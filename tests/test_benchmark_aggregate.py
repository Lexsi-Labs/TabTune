"""Tests for tabtune.benchmarking (TabArena protocol and aggregation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _helpers import knn_clf, knn_reg, make_clf, make_reg

pytestmark = pytest.mark.benchmarking


# ---------------------------------------------------------------- fake OpenML


class _FakeDataset:
    def __init__(self, X, y):
        self._X, self._y = X, y
        self.default_target_attribute = "y"

    def get_data(self, target=None, **kwargs):
        return self._X, self._y, [False] * self._X.shape[1], list(self._X.columns)


class _FakeTask:
    """Mimics openml.tasks.OpenMLSupervisedTask: dataset + repeated CV splits."""

    def __init__(self, X, y, kind, n_folds=3, n_repeats=2, seed=0):
        self.task_type = f"Supervised {kind.title()}"
        self.target_name = "y"
        self._ds = _FakeDataset(X, y)
        self.split_calls = []
        rng = np.random.default_rng(seed)
        self._splits = {}
        for r in range(n_repeats):
            perm = rng.permutation(len(X))
            for f, te in enumerate(np.array_split(perm, n_folds)):
                self._splits[(r, f)] = (np.setdiff1d(perm, te), np.sort(te))

    def get_dataset(self):
        return self._ds

    def get_train_test_split_indices(self, fold=0, repeat=0, sample=0):
        self.split_calls.append((fold, repeat))
        return self._splits[(repeat, fold)]


@pytest.fixture
def fake_openml(monkeypatch):
    openml = pytest.importorskip("openml")
    Xc, yc = make_clf(n=120, k=2, seed=0)
    Xm, ym = make_clf(n=120, k=3, seed=1)
    Xr, yr = make_reg(n=120, seed=2)
    tasks = {1: _FakeTask(Xc, yc, "classification"), 2: _FakeTask(Xm, ym, "classification"),
             3: _FakeTask(Xr, yr, "regression")}

    def get_task(tid, *args, **kwargs):
        if tid == 99:
            raise RuntimeError("network disabled in tests")
        return tasks[tid]

    def get_suite(suite_id):
        class _Suite:
            tasks = [1, 2, 3]

        assert suite_id == 457
        return _Suite()

    monkeypatch.setattr(openml.tasks, "get_task", get_task)
    monkeypatch.setattr(openml.study, "get_suite", get_suite)
    return tasks


def test_tabarena_protocol_uses_official_splits(fake_openml):
    from sklearn.dummy import DummyClassifier

    from tabtune.benchmarking.tabarena_protocol import RESULT_COLUMNS, TabArenaProtocol

    proto = TabArenaProtocol(task_ids=[1, 2], folds=range(2), repeats=range(2))
    df = proto.run({"knn": knn_clf(5), "dummy": DummyClassifier()})
    assert list(df.columns) == RESULT_COLUMNS
    assert len(df) == 2 * 2 * 2 * 2
    assert (df["status"] == "ok").all()
    assert set(df.loc[df.task == 1, "metric"]) == {"roc_auc"}
    assert set(df.loc[df.task == 2, "metric"]) == {"log_loss"}
    # error is lower-is-better
    assert np.allclose(df.loc[df.task == 1, "error"], 1 - df.loc[df.task == 1, "score"])
    assert np.allclose(df.loc[df.task == 2, "error"], -df.loc[df.task == 2, "score"])
    assert set(fake_openml[1].split_calls) == {(0, 0), (1, 0), (0, 1), (1, 1)}
    knn = df[(df.model == "knn") & (df.task == 1)]["score"].mean()
    dummy = df[(df.model == "dummy") & (df.task == 1)]["score"].mean()
    assert knn > dummy


def test_tabarena_protocol_suite_regression_and_failures(fake_openml):
    from tabtune.benchmarking.tabarena_protocol import TabArenaProtocol

    class Boom:
        def fit(self, X, y):
            raise ValueError("boom")

        def predict(self, X):  # pragma: no cover
            return None

    models = {"knn": {"classification": knn_clf(5), "regression": knn_reg(5)},
              "factory": lambda task_type: knn_clf(3) if task_type == "classification"
              else knn_reg(3),
              "boom": Boom()}
    df = TabArenaProtocol(folds=[0], repeats=[0]).run(models, max_tasks=3)
    assert set(df["task"]) == {1, 2, 3}
    reg = df[df.task == 3]
    assert set(reg["metric"]) == {"rmse"} and set(reg["task_type"]) == {"regression"}
    ok = reg[reg.status == "ok"]
    assert (ok["error"] > 0).all() and np.allclose(ok["error"], -ok["score"])
    assert (df[df.model == "boom"]["status"] == "failed").all()
    assert df[df.model == "boom"]["reason"].str.contains("boom").all()

    broken = TabArenaProtocol(task_ids=[99], folds=[0]).run({"knn": knn_clf()})
    assert broken["status"].tolist() == ["failed"] and "load" in broken["reason"].iloc[0]


def test_tabarena_protocol_task_loader_injection():
    from tabtune.benchmarking.tabarena_protocol import TabArenaProtocol

    X, y = make_clf(n=60, k=2)
    task = _FakeTask(X, y, "classification", n_folds=3, n_repeats=1)
    df = TabArenaProtocol(task_ids=[7], folds=[0, 1, 2], metric="accuracy",
                          task_loader=lambda tid: task, max_train_rows=30).run(
        {"knn": knn_clf(3)})
    assert len(df) == 3 and set(df["metric"]) == {"accuracy"}
    assert df["score"].between(0, 1).all()


# ---------------------------------------------------------------- aggregation


def _synthetic_results(n_tasks=12, seed=0):
    rng = np.random.default_rng(seed)
    strength = {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6}
    rows = []
    for t in range(n_tasks):
        for fold in range(2):
            for m, s in strength.items():
                score = s + 0.08 * rng.normal()
                rows.append({"task": t, "fold": fold, "repeat": 0, "model": m,
                             "score": score, "error": 1 - score, "predict_s": 0.01 / s,
                             "status": "ok"})
    return pd.DataFrame(rows)


def test_normalized_scores_and_ranks():
    from tabtune.benchmarking.aggregate import average_ranks, normalized_scores

    df = _synthetic_results()
    norm = normalized_scores(df)
    assert norm.shape == (12, 4)
    assert np.allclose(norm.max(axis=1), 1.0) and np.allclose(norm.min(axis=1), 0.0)
    assert norm.mean().idxmax() == "A"
    ranks = average_ranks(df)
    assert list(ranks.index) == ["A", "B", "C", "D"]
    assert ranks.mean() == pytest.approx(2.5)
    flipped = average_ranks(df, value="error", higher_is_better=False)
    assert list(flipped.index) == list(ranks.index)
    tie = pd.DataFrame({"task": [0, 0], "model": ["x", "y"], "score": [1.0, 1.0]})
    assert (normalized_scores(tie).to_numpy() == 1.0).all()


def test_elo_orders_models_with_cis():
    from tabtune.benchmarking.aggregate import elo_ratings

    df = _synthetic_results()
    elo = elo_ratings(df, n_bootstrap=50, random_state=0)
    assert list(elo["model"]) == ["A", "B", "C", "D"]
    assert elo["elo"].mean() == pytest.approx(1000.0)
    assert (elo["ci_low"] <= elo["elo"] + 1e-6).all() and (elo["elo"] <= elo["ci_high"] + 1e-6).all()
    anchored = elo_ratings(df, n_bootstrap=0, anchor="D")
    assert anchored.set_index("model").loc["D", "elo"] == pytest.approx(1000.0)
    online = elo_ratings(df, n_bootstrap=10, method="online", k=4, random_state=1)
    assert online["model"].iloc[0] == "A"
    again = elo_ratings(df, n_bootstrap=50, random_state=0)
    pd.testing.assert_frame_equal(elo, again)


def test_elo_bradley_terry_matches_probability():
    """A beats B in 75 % of tasks -> rating gap ~ 400 log10(3) ~ 191."""
    from tabtune.benchmarking.aggregate import elo_ratings

    rows = []
    for t in range(400):
        a_wins = t % 4 != 0
        rows += [{"task": t, "model": "A", "score": 1.0 if a_wins else 0.0},
                 {"task": t, "model": "B", "score": 0.0 if a_wins else 1.0}]
    elo = elo_ratings(pd.DataFrame(rows), n_bootstrap=0, l2=1e-6).set_index("model")["elo"]
    assert elo["A"] - elo["B"] == pytest.approx(400 * np.log10(3), rel=0.02)


def test_friedman_and_nemenyi():
    from scipy import stats

    from tabtune.benchmarking.aggregate import average_ranks, friedman_test, nemenyi_cd

    df = _synthetic_results(n_tasks=15)
    res = friedman_test(df)
    assert res["p_value"] < 1e-3 and res["n_models"] == 4 and res["n_datasets"] == 15
    # chi2_F formula from Demsar (2006) Eq. 2
    R = average_ranks(df)
    n, k = 15, 4
    chi2 = 12 * n / (k * (k + 1)) * (np.sum(R.to_numpy() ** 2) - k * (k + 1) ** 2 / 4)
    assert res["statistic"] == pytest.approx(chi2, rel=1e-6)
    # Demsar Table 5: q_0.05 for k=4 is 2.569
    cd = nemenyi_cd(R, n_datasets=15)
    assert cd == pytest.approx(2.569 * np.sqrt(4 * 5 / (6 * 15)), rel=1e-3)
    assert nemenyi_cd(4, 15) == pytest.approx(cd)
    assert stats.studentized_range is not None


def test_win_rate_and_improvability():
    from tabtune.benchmarking.aggregate import improvability, win_rate_matrix

    df = _synthetic_results()
    wr = win_rate_matrix(df)
    assert wr.loc["A", "D"] == pytest.approx(1.0)
    off = ~np.eye(4, dtype=bool)
    assert np.allclose((wr + wr.T).to_numpy()[off], 1.0)
    imp = improvability(df)
    assert imp.index[0] == "A" and imp["A"] < imp["D"]
    assert (imp >= 0).all()
    with pytest.raises(ValueError):
        improvability(df.assign(error=-1.0))
