CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_files_embedding_halfvec_512_hnsw
ON files
USING hnsw (
    (subvector(contrastive_embedding, 1, 512)::halfvec(512)) halfvec_cosine_ops
)
WHERE contrastive_embedding IS NOT NULL;
