"""Recreate the guide's offline song maps with Python 3.14 on macOS arm64.

Use scikit-learn==1.8.0 numpy==2.3.5 scipy==1.17.0 umap-learn==0.5.9.post2
pynndescent==0.5.13 numba==0.63.0b1. Neither data nor training code is fetched
by the reader. Use --check to compare neighbour ranks on the original system.
Numerical libraries and platforms can change stochastic embeddings.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP

OUT = Path(__file__).resolve().parents[1] / "components/labs/pca/song-maps.json"
FEATURES = ["Tempo", "Bass", "Acoustic", "Energy"]
# All four scores are invented on the same 0-10 scale. Use Euclidean distances.
TRACKS = [
    ("Mist", "Classical", [2, 2, 10, 2]),
    ("River", "Classical", [4, 3, 9, 3]),
    ("Bloom", "Classical", [7, 2, 9, 5]),
    ("Gale", "Classical", [8, 5, 8, 9]),
    ("Dawn", "Classical", [3, 6, 8, 4]),
    ("Ink", "Jazz", [4, 6, 8, 3]),
    ("Brass", "Jazz", [7, 5, 7, 8]),
    ("Steps", "Jazz", [6, 7.2, 6, 5]),
    ("Velvet", "Jazz", [3, 5, 6, 2]),
    ("Swing", "Jazz", [8, 4, 8, 6]),
    ("Pulse", "Electronic", [9, 9, 1, 9]),
    ("Glass", "Electronic", [4, 5, 3, 4]),
    ("Dusk", "Electronic", [3, 7, 2, 2]),
    ("Drift", "Electronic", [5, 8, 4, 4]),
    ("Rush", "Electronic", [8, 6, 2.2, 9]),
]


def calculate():
    x = np.array([row for _, _, row in TRACKS], dtype=float)
    maps = {"pca": PCA(n_components=2, svd_solver="full").fit_transform(x)}
    for seed in [17, 42]:
        maps[f"tsne{seed}"] = TSNE(
            perplexity=4, method="exact", init="random", random_state=seed, max_iter=1000,
            learning_rate="auto", metric="euclidean"
        ).fit_transform(x)
        maps[f"umap{seed}"] = UMAP(
            n_neighbors=4, min_dist=0.1, n_jobs=1, init="random", random_state=seed,
            metric="euclidean", n_epochs=500
        ).fit_transform(x)
    return {
        "features": FEATURES,
        "songs": [dict(name=name, genre=g, features=f) for name, g, f in TRACKS],
        "maps": {k: v.astype(float).round(6).tolist() for k, v in maps.items()},
    }


def neighbours(rows):
    a = np.asarray(rows)
    distances = np.linalg.norm(a[:, None] - a[None, :], axis=2)
    return np.argsort(distances, kind="stable")[:, 1:4].tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = calculate()
    if parser.parse_args().check:
        saved = json.loads(OUT.read_text())
        assert result["songs"] == saved["songs"] and result["features"] == saved["features"]
        for key, rows in result["maps"].items():
            assert neighbours(rows) == neighbours(saved["maps"][key]), key
    else:
        OUT.write_text(json.dumps(result, indent=2) + "\n")
