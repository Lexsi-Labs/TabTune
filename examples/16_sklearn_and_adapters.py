"""TabTune: scikit-learn estimators, ContextView and plugins.

Runs on CPU in seconds (xRFM trains from scratch, no weight download).
"""
import warnings

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split

from tabtune import TabularPipeline
from tabtune.adapters import ContextView
from tabtune.sklearn import TabTuneClassifier

warnings.filterwarnings("ignore")
X, y = make_classification(n_samples=400, n_features=6, n_informative=4, n_classes=3,
                           n_clusters_per_class=1, random_state=0)
X = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
y = pd.Series(y)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

# 1. Any TabTune model is a real sklearn estimator
clf = TabTuneClassifier(model="XRFM", model_params={"random_state": 0})
print("5-fold CV accuracy:", cross_val_score(clf, X_tr, y_tr, cv=5).mean().round(3))
gs = GridSearchCV(TabTuneClassifier(model="XRFM"),
                  {"model_params": [{"random_state": 0}, {"random_state": 1}]}, cv=3)
print("GridSearchCV best:", gs.fit(X_tr, y_tr).best_score_.round(3))

# 2. ContextView: re-condition a fitted in-context model cheaply
pipe = TabularPipeline("XRFM", model_params={"random_state": 0}).fit(X_tr, y_tr)
with ContextView(pipe) as view:
    view.fit_context(X_tr.iloc[:100], y_tr.iloc[:100])        # small context
    small = (view.predict(X_te) == y_te.to_numpy()).mean()
print(f"accuracy with 100-row context: {small:.3f} | full context: "
      f"{(pipe.predict(X_te) == y_te.to_numpy()).mean():.3f}")
print("swap group:", ContextView(pipe).capabilities.extra["group"])
