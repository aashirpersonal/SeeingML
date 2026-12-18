from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, stratify=wine.target, random_state=42
)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

# Here the units differ widely. Scale inside each training fold.
pipe = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1.0),
)

# Jointly tune margin strictness C and RBF reach gamma via Cross-Validation
grid = GridSearchCV(
    pipe,
    param_grid={
        "svc__C": [0.1, 1.0, 10.0],
        "svc__gamma": ["scale", 0.05, 0.5],
    },
    cv=5,
)
grid.fit(X_train, y_train)
print("Best SVM params:", grid.best_params_)
print("Support vectors used:", grid.best_estimator_.named_steps["svc"].n_support_)
print("Test accuracy:", round(grid.score(X_test, y_test), 3))
