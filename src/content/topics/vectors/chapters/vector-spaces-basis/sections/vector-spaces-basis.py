import numpy as np

# Collinear columns: col 2 = 2 * col 1
X_bad = np.array([[2.0, 4.0], [1.0, 2.0], [3.0, 6.0]])
print("Rank of proportional columns:", np.linalg.matrix_rank(X_bad))  # 1 (deficient!)

# Orthonormal rotation matrix Q at 35 degrees
theta = np.deg2rad(35)
Q = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
p = np.array([3.5, 2.5])
print("Rotated coordinates z = Q.T @ p:", np.round(Q.T @ p, 2))   # [4.30, 0.04]
