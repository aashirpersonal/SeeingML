from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=2000, weights=[0.95, 0.05], random_state=42)

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, classification_report
import numpy as np

# Fit on the training split, then choose a threshold on validation data.
model = LogisticRegression()
model.fit(X_train, y_train)
probs = model.predict_proba(X_val)[:, 1]

print("Validation average precision:", round(average_precision_score(y_val, probs), 3))

# Pick the threshold that maximizes F1 on validation
prec, rec, thresholds = precision_recall_curve(y_val, probs)
f1_scores = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
best_t = thresholds[np.argmax(f1_scores)]

preds = (model.predict_proba(X_test)[:, 1] >= best_t).astype(int)
print(f"Best validation threshold: {best_t:.2f}")
print(classification_report(y_test, preds, digits=3))
