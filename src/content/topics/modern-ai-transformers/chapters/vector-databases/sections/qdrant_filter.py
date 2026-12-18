from qdrant_client import QdrantClient, models

client = QdrantClient(":memory:")
client.create_collection(
    collection_name="docs",
    vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
)
client.upsert("docs", points=[
    models.PointStruct(id=1, vector=[1.0, 0.0], payload={"verified": False}),
    models.PointStruct(id=2, vector=[0.9, 0.1], payload={"verified": True}),
])
hits = client.query_points(
    collection_name="docs",
    query=[1.0, 0.0],
    query_filter=models.Filter(must=[
        models.FieldCondition(key="verified", match=models.MatchValue(value=True))
    ]),
    limit=1,
)
print("Closest verified document:", hits.points[0].id)  # 2
client.close()
