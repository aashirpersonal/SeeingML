import faiss
import numpy as np

faiss.omp_set_num_threads(1)
rng = np.random.default_rng(42)
vectors = rng.normal(size=(4100, 32)).astype("float32")
faiss.normalize_L2(vectors)  # dot product now equals cosine similarity
xb, queries = vectors[:4000], vectors[4000:]

exact = faiss.IndexFlatIP(32)
exact.add(xb)
_, truth = exact.search(queries, 5)

hnsw = faiss.IndexHNSWFlat(32, 16, faiss.METRIC_INNER_PRODUCT)
hnsw.add(xb)
hnsw.hnsw.efSearch = 32
ivfpq = faiss.IndexIVFPQ(faiss.IndexFlatIP(32), 32, 32, 8, 4, faiss.METRIC_INNER_PRODUCT)
ivfpq.train(xb)
ivfpq.add(xb)
# Keep the cells fixed when isolating the effect of compression.
centers = faiss.clone_index(ivfpq.quantizer)
ivfflat = faiss.IndexIVFFlat(centers, 32, 32, faiss.METRIC_INNER_PRODUCT)
ivfflat.add(xb)

def recall(index):
    _, ids = index.search(queries, 5)
    matches = sum(len(set(row) & set(ref)) for row, ref in zip(ids, truth))
    return matches / truth.size

print("HNSW recall@5:", recall(hnsw))
for probes in (4, 32):
    ivfpq.nprobe = ivfflat.nprobe = probes
    print(probes, "probes, recall@5 for IVF-Flat and IVF-PQ:",
          recall(ivfflat), recall(ivfpq))
