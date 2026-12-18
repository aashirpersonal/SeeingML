BEGIN;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TEMP TABLE demo_docs (
  id INT PRIMARY KEY, verified BOOLEAN, embedding vector(2)
) ON COMMIT DROP;
INSERT INTO demo_docs VALUES (1, false, '[1,0]'), (2, true, '[0.9,0.1]');

CREATE INDEX ON demo_docs USING hnsw (embedding vector_cosine_ops);
SET LOCAL hnsw.iterative_scan = strict_order;

SELECT id, 1 - (embedding <=> '[1,0]'::vector) AS cosine_similarity
FROM demo_docs
WHERE verified
ORDER BY embedding <=> '[1,0]'::vector
LIMIT 1;
ROLLBACK;
