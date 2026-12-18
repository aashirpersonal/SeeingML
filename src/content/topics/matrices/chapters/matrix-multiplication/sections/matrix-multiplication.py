import numpy as np

R = np.array([[0, -1], [1, 0]])    # Rotate 90 deg CCW
S = np.array([[1,  1], [0, 1]])    # Horizontal shear
x = np.array([2, 1])

print("S @ R =", S @ R)
print("R @ S =", R @ S)
print("S @ R @ x =", S @ R @ x)    # [ 1, 2]
print("R @ S @ x =", R @ S @ x)    # [-1, 3]  (Different!)
print("det(S @ R) =", round(np.linalg.det(S @ R), 2))

import torch
layer = torch.nn.Linear(4, 3)
X = torch.ones(2, 4)
print(layer.weight.shape)  # (3, 4)
torch.testing.assert_close(layer(X), X @ layer.weight.T + layer.bias)
