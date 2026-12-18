import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Features: [Amount (£), Distance from home (km)]
X = np.array([
    [45, 5], [110, 18], [220, 12], [520, 15], [160, 210],
    [480, 360], [640, 260], [790, 140], [920, 420], [310, 450],
])
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X, y)

# Same model and purchase for both decisions
prob = model.predict_proba([[400, 225]])[0, 1]
print(f"Model score: {prob:.1%}")
for threshold in [0.35, 0.80]:
    print("Cutoff:", threshold, "alert:", prob >= threshold)
