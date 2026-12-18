import numpy as np

# Four centred rows with population variances 1 and covariance 0.8.
X = np.array([[-1., -1.4], [-1., -0.2], [1., 0.2], [1., 1.4]])
Sigma = X.T @ X / len(X)
eigenvalues, eigenvectors = np.linalg.eigh(Sigma)
pc1 = eigenvectors[:, -1]
print("Eigenvalues (PC1, PC2):", np.round(eigenvalues[::-1], 2))  # [1.8, 0.2]
print("PC1 eigenvector:", np.round(pc1, 2))  # ±[0.71, 0.71]
scores = X @ pc1
print("Projected coordinates:", scores.round(3))
print("Projected variance:", scores.var().round(3))  # 1.8
np.testing.assert_allclose(scores.var(), eigenvalues[-1])
