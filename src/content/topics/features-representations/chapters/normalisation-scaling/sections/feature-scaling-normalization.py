from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

wine = load_wine()
X_train, X_val, y_train, y_val = train_test_split(
    wine.data, wine.target, stratify=wine.target, random_state=42
)

# Inject an extreme value in one training column.
X_train[0, 0] *= 1000
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.neighbors import KNeighborsClassifier

# Standard default for clean numeric columns
clean_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))

# Median and IQR resist extremes, but extreme rows still exist.
robust_pipe = make_pipeline(RobustScaler(), KNeighborsClassifier(n_neighbors=5))

# Compare on validation data before committing to a scaler.
for name, pipe in [("standard", clean_pipe), ("robust", robust_pipe)]:
    pipe.fit(X_train, y_train)
    print(name, "validation accuracy:", round(pipe.score(X_val, y_val), 3))
    print("Scale of first feature:", round(pipe[0].scale_[0], 2))
