"""Survival analysis with any TFM via the discrete-time hazard reduction."""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from tabtune.tasks import DiscreteTimeSurvival, concordance_index

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)

# --- survival: right-censored time-to-event data
n = 400
X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["age", "bmi", "bp", "chol"])
hazard = np.exp(0.8 * X["age"] - 0.5 * X["bp"])
t_event = rng.exponential(1 / hazard)
t_cens = rng.exponential(1.5, size=n)
time, event = np.minimum(t_event, t_cens), (t_event <= t_cens).astype(int)
surv = DiscreteTimeSurvival(base=LogisticRegression(max_iter=1000), n_bins=12)
surv.fit(X[:300], time=time[:300], event=event[:300])
risk = surv.predict_risk(X[300:])
print("C-index:", round(concordance_index(time[300:], event[300:], risk), 3))
S = surv.predict_survival_function(X[300:])
print("survival curve columns:", list(S.columns)[:4], "...")
