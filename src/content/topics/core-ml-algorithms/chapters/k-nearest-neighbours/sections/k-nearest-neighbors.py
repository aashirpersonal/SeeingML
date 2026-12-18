from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, stratify=wine.target, random_state=42
)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

# Each fold learns its own scale from the training rows.
pipe = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(),
)

# Three classes can tie at odd K. Compare both voting rules over a mix of K values.
grid = GridSearchCV(
    pipe,
    param_grid={
        "kneighborsclassifier__n_neighbors": [3, 4, 5, 7, 10, 11, 15],
        "kneighborsclassifier__weights": ["uniform", "distance"],
    },
    cv=5,
)
grid.fit(X_train, y_train)
print("Mean validation accuracy:", round(grid.best_score_, 3))
print("Best KNN settings:", grid.best_params_)
print("Test accuracy:", round(grid.score(X_test, y_test), 3))
