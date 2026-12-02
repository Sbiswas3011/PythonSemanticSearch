CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_files_embedding_halfvec_256_hnsw
ON files
USING hnsw (
    (subvector(contrastive_embedding, 1, 256)::halfvec(256)) halfvec_cosine_ops
)
WHERE contrastive_embedding IS NOT NULL;