from sklearn.model_selection import StratifiedKFold, GroupKFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.datasets import make_classification
import numpy as np

# Example data. Fit the scaler separately in each training fold.
X, y = make_classification(n_samples=100, weights=[0.85, 0.15], random_state=42)
pipe = make_pipeline(StandardScaler(), LogisticRegression())

# 1. Classification with rare classes -> Stratified 5-Fold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
print(f"5-Fold CV: {scores.mean():.3f} ± {scores.std():.3f}")

# Repeated patient IDs illustrate how to hold whole groups out.
patient_ids = np.repeat(np.arange(20), 5)
train, val = next(GroupKFold(n_splits=5).split(X, y, groups=patient_ids))
assert set(patient_ids[train]).isdisjoint(patient_ids[val])
# For observations in time order, inspect each train/validation boundary.
for train, val in TimeSeriesSplit(n_splits=5).split(X):
    print("Last training index", train[-1], "first validation index", val[0])
