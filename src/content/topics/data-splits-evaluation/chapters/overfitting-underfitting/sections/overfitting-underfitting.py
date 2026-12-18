import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error

# Example temperatures and café sales, in three separate sets
X_train = np.array([8, 11, 13, 15, 18, 20, 23, 24, 26, 28, 31])[:, None]
y_train = np.array([8, 12, 17, 28, 23, 37, 42, 49, 48, 50, 51])
X_val, y_val = np.array([[10], [16], [27]]), np.array([11, 22, 49])
X_test, y_test = np.array([[12], [19], [29]]), np.array([14, 32, 51])
raw_poly = make_pipeline(PolynomialFeatures(9), StandardScaler(), Ridge(alpha=1e-7))
calm_poly = make_pipeline(PolynomialFeatures(9), StandardScaler(), Ridge(alpha=0.5))

raw_poly.fit(X_train, y_train)
calm_poly.fit(X_train, y_train)

def validation_error(model):
    return root_mean_squared_error(y_val, model.predict(X_val))

chosen = min((raw_poly, calm_poly), key=validation_error)
print("Chosen penalty:", chosen[-1].alpha)
print("Final test RMSE:", round(root_mean_squared_error(y_test, chosen.predict(X_test)), 2))
