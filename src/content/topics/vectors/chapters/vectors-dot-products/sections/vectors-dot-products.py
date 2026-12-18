import numpy as np

u = np.array([4.0, 0.0])
v = np.array([2.83, 2.83])

dot = np.dot(u, v)                             # 11.32
l2_v = np.linalg.norm(v, ord=2)                # 4.00
l1_v = np.linalg.norm(v, ord=1)                # 5.66
cos_sim = dot / (np.linalg.norm(u) * l2_v)     # 0.71 (cos 45 deg)
print(f"dot = {dot:.2f}, L2 = {l2_v:.2f}, L1 = {l1_v:.2f}, cosine = {cos_sim:.2f}")
