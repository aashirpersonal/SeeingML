import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import load_diabetes

# 1. Cyclical clock encoding for hour of day (0..23)
hour = np.array([23, 0, 1, 12])
hour_sin = np.sin(2 * np.pi * hour / 24)
hour_cos = np.cos(2 * np.pi * hour / 24)
print(np.column_stack([hour, hour_sin, hour_cos]).round(2))

# 2. Learn the scale inside each training fold using example data.
data = load_diabetes(scaled=False)
X_train, y_train, feature_names = data.data, data.target, data.feature_names
pipe = make_pipeline(StandardScaler(), Lasso(max_iter=10000))
search = GridSearchCV(pipe, {"lasso__alpha": [0.1, 1, 5, 10]}, cv=5)
lasso = search.fit(X_train, y_train).best_estimator_
kept = [name for name, w in zip(feature_names, lasso[-1].coef_) if w != 0]
print("Chosen penalty:", search.best_params_["lasso__alpha"])
print("Selected features:", kept)
