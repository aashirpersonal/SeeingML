import numpy as np
from xgboost import XGBRegressor

rng = np.random.default_rng(42)
week = 7 * 24
time = np.arange(6 * week)
hour, weekday = time % 24, (time // 24) % 7
X = np.column_stack([hour, weekday])
rush = np.isin(hour, [8, 9, 17, 18]) & (weekday < 5)
y = rng.poisson(45 + 55 * ((hour >= 7) & (hour <= 20)) + 90 * rush)

# Keep every validation hour later than every training hour.
train = slice(0, 4 * week)
valid = slice(4 * week, 5 * week)
test = slice(5 * week, None)

models = []
for rate in [0.05, 0.3]:
    model = XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse",
        n_estimators=500, max_depth=3, learning_rate=rate,
        early_stopping_rounds=20, random_state=42, n_jobs=1,
    )
    model.fit(X[train], y[train], eval_set=[(X[valid], y[valid])], verbose=False)
    models.append(model)
    print(rate, "best round", model.best_iteration + 1, "validation RMSE", model.best_score)

chosen = min(models, key=lambda m: m.best_score)
# predict() automatically uses the best iteration after early stopping.
errors = y[test] - chosen.predict(X[test])
print("Test RMSE in bikes per hour:", np.sqrt(np.mean(errors ** 2)))
