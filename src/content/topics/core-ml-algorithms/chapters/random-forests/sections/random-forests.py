from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

wine = load_wine()
X_train, X_val, y_train, y_val = train_test_split(
    wine.data, wine.target, stratify=wine.target, random_state=42
)

feature_names = wine.feature_names
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

rf = RandomForestClassifier(
    n_estimators=80,
    max_features="sqrt",  # sample features at each split
    oob_score=True,       # free Out-of-Bag validation estimate
    n_jobs=1,
    random_state=42,
)
rf.fit(X_train, y_train)
print("Built-in OOB accuracy:", round(rf.oob_score_, 3))

# Drop in validation accuracy after shuffling one column.
# Correlated columns can mask each other’s contributions.
perm = permutation_importance(rf, X_val, y_val, n_repeats=10, random_state=42)
for name, mean in sorted(zip(feature_names, perm.importances_mean), key=lambda x: -x[1]):
    print(f"{name:24s} -> {mean:.4f}")
