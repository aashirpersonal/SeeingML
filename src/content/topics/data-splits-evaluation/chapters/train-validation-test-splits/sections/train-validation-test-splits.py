from sklearn.datasets import make_classification

X, y = make_classification(n_samples=2000, weights=[0.95, 0.05], random_state=42)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Split FIRST, preserving rare class ratios with stratify=y
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=300, stratify=y_temp, random_state=42
)  # 1400 train / 300 validation / 300 test

# 2. Wrap scaler + model in a Pipeline so scaling fits on X_train ONLY
pipe = make_pipeline(StandardScaler(), LogisticRegression())
pipe.fit(X_train, y_train)

print("Split sizes:", len(y_train), len(y_val), len(y_test))
print("Validation accuracy:", round(pipe.score(X_val, y_val), 3))
# Open X_test ONCE after all tuning is finished:
print("Final Test accuracy:", round(pipe.score(X_test, y_test), 3))
