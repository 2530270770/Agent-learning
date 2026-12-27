from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str
    openai_base_url: str | None = None
    llm_model: str
    llm_thinking_enabled: bool = False
    app_env: str = "dev"
    log_level: str = "INFO"
    tavily_api_key: str

    vector_store_backend: str
    faiss_index_dir: str = "data/index/langchain_faiss"
    embedding_dimension: int = 512
    milvus_uri: str = "http://localhost:19530"
    milvus_collection_name: str = "knowledge_chunks"
    milvus_sparse_collection_name: str = "knowledge_chunks_sparse"
    # Hierarchical indexes stay isolated from the existing flat RAG collections.
    milvus_hierarchical_collection_name: str = "knowledge_chunks_hierarchical"
    milvus_hierarchical_sparse_collection_name: str = "knowledge_chunks_hierarchical_sparse"
    milvus_metric_type: str = "IP"
    milvus_bm25_k1: float = 1.2
    milvus_bm25_b: float = 0.75
    milvus_index_type: str = "FLAT"
    milvus_ivf_nlist: int = 128
    milvus_ivf_nprobe: int = 16
    milvus_hnsw_m: int = 16
    milvus_hnsw_ef_construction: int = 200
    milvus_hnsw_ef: int = 64

    # PostgreSQL is optional and is only needed by hierarchical ParentStore.
    postgres_dsn: str | None = None

    # Require stronger sibling coverage before replacing L2 sections with the full L1 document.
    hierarchical_l2_to_l1_merge_threshold: float = 0.8

    hybrid_candidate_multiplier: int = 2
    hybrid_rrf_k: int = 60

    # Cross-Encoder reranking runs after RRF / hierarchical auto-merging.
    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_candidate_multiplier: int = 3
    reranker_batch_size: int = 16
    reranker_max_length: int = 1024
    reranker_device: str | None = None

    # Set size to 0 or enabled=false to disable the in-process query vector cache.
    query_embedding_cache_enabled: bool = True
    query_embedding_cache_size: int = 512


settings = Settings()
