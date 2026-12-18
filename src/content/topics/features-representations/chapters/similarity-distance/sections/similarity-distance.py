import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

tweet  = np.array([[4, 0.5]])
report = np.array([[16, 2]])
recipe = np.array([[0.5, 8]])

print("Euclidean (tweet vs report):", round(np.linalg.norm(tweet - report), 2))
print("Euclidean (tweet vs recipe):", round(np.linalg.norm(tweet - recipe), 2))
print("Cosine    (tweet vs report):", round(cosine_similarity(tweet, report)[0, 0], 2))
print("Cosine    (tweet vs recipe):", round(cosine_similarity(tweet, recipe)[0, 0], 2))
