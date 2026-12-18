from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)

# Fit each candidate on the same rows. Reserve the test split.
for target in (0.75, 0.90, None):
    steps = [StandardScaler()]
    if target is not None:
        steps.append(PCA(n_components=target, svd_solver="full"))
    pipe = make_pipeline(*steps, LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)
    if target is None:
        print("Original features:", X_train.shape[1])
    else:
        pca = pipe.named_steps["pca"]
        print("Target:", target, "| Components:", pca.n_components_)
        print("Variance kept:", round(pca.explained_variance_ratio_.sum(), 3))
    print("Validation accuracy:", round(pipe.score(X_val, y_val), 3))
