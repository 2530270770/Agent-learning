from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str
    openai_base_url: str | None = None
    llm_model: str
    # DeepSeek 思考模式开关；默认关闭，避免简单任务消耗额外推理 Token。
    llm_thinking_enabled: bool = False
    app_env: str = "dev"
    log_level: str = "INFO"
    tavily_api_key: str

    # Dense retrieval backend. FAISS remains the default local/test backend.
    vector_store_backend: str 
    faiss_index_dir: str = "data/index/langchain_faiss"
    # Must match the output dimension of the configured dense embedding model.
    # BGE-small-zh-v1.5 returns 512 dimensions by default.
    embedding_dimension: int = 512
    milvus_uri: str = "http://localhost:19530"
    milvus_collection_name: str = "knowledge_chunks"
    milvus_sparse_collection_name: str = "knowledge_chunks_sparse"
    milvus_metric_type: str = "IP"
    milvus_bm25_k1: float = 1.2
    milvus_bm25_b: float = 0.75
    # Milvus ANN index configuration. FLAT is the exact-search default.
    milvus_index_type: str = "FLAT"
    milvus_ivf_nlist: int = 128
    milvus_ivf_nprobe: int = 16
    milvus_hnsw_m: int = 16
    milvus_hnsw_ef_construction: int = 200
    milvus_hnsw_ef: int = 64

    # Hybrid retrieval candidate pool. Lower values reduce Milvus result transfer
    # and RRF work, at the possible cost of recall.
    hybrid_candidate_multiplier: int = 2
    hybrid_rrf_k: int = 60


settings = Settings()
