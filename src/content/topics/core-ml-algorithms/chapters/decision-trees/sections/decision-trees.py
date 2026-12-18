import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# Fictional past decisions, with 12% probability of reversing each label.
rng = np.random.default_rng(42)
credit = rng.integers(300, 851, 800)
income = rng.integers(15000, 95001, 800)
X = np.column_stack([credit, income])
y = (credit >= 650) & (income >= 35000)
y = np.logical_xor(y, rng.random(len(y)) < 0.12)

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)

best = None
for alpha in [0.0, 0.001, 0.005, 0.01, 0.05, 0.2]:
    tree = DecisionTreeClassifier(
        criterion="gini", min_samples_leaf=2, ccp_alpha=alpha, random_state=42
    ).fit(X_train, y_train)
    leaves = tree.get_n_leaves()
    score = tree.score(X_val, y_val)
    print(f"alpha={alpha:g} leaves={leaves} train={tree.score(X_train, y_train):.3f} val={score:.3f}")
    # If validation scores tie, prefer the smaller tree.
    if best is None or (score, -leaves) > best[:2]:
        best = (score, -leaves, tree)

chosen = best[2]
print(export_text(chosen, feature_names=["credit_score", "annual_income"]))
print("Final test accuracy:", round(chosen.score(X_test, y_test), 3))
