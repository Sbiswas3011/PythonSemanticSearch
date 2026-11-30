CREATE INDEX CONCURRENTLY idx_files_embedding_halfvec_hnsw
ON files
USING hnsw (
    (contrastive_embedding::halfvec(768)) halfvec_cosine_ops
)
WHERE contrastive_embedding IS NOT NULL;