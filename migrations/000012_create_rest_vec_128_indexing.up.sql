CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_files_embedding_halfvec_128_hnsw
ON files
USING hnsw (
    (subvector(contrastive_embedding, 1, 128)::halfvec(128)) halfvec_cosine_ops
)
WHERE contrastive_embedding IS NOT NULL;