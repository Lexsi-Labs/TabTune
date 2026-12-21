"""Explain any tabular foundation model: Shapley, interactions, reason codes, valuation."""
import warnings

import pandas as pd
from sklearn.datasets import make_classification

from tabtune import TabularPipeline
from tabtune.explain import ICLExplainer, ReasonCodeGenerator, ShapleyInteractions, knn_shapley

warnings.filterwarnings("ignore")
X, y = make_classification(n_samples=300, n_features=5, n_informative=3, random_state=1)
X = pd.DataFrame(X, columns=["income", "debt", "age", "tenure", "utilisation"])
y = pd.Series(y)
pipe = TabularPipeline("XRFM", model_params={"random_state": 0}).fit(X[:200], y[:200])

# Remove-and-recontextualise Shapley values (one cheap context refit per coalition)
ex = ICLExplainer(pipe, method="exact", removal="recontext").fit(X[:200], y[:200])
expl = ex.explain(X[200:205])
print(expl.to_frame().round(3))
print("efficiency gap:", float(expl.efficiency_gap()))
print("global importance:\n", expl.global_importance().round(3))

inter = ShapleyInteractions(pipe, index="k-SII").fit(X[:200], y[:200]).explain(X[200:202])
print("pairwise interaction matrix shape:", inter.values.shape)

rc = ReasonCodeGenerator(expl, top_k=2, direction="adverse")
print("reason codes, row 0:", [(r.feature, round(r.contribution, 3)) for r in rc.reason_codes(X[200:205])[0]])

vals = knn_shapley(X[:200], y[:200], X[200:], y[200:], k=5)
print("lowest-value context rows (possible label noise):", list(vals.nsmallest(3).index))
